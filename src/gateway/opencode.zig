const std = @import("std");
const secret = @import("../core/auth/secret.zig");
const stream_provider = @import("../core/agent/stream_provider.zig");
const io_mod = @import("../core/shared/io.zig");
const model_provider = @import("../core/config/model_provider.zig");
const types = @import("../core/shared/types.zig");
const opencode_session = @import("../core/auth/opencode_session.zig");
const opencode_models = @import("opencode_models.zig");
const gateway_client = @import("client.zig");
const chat_completions_protocol = @import("chat_completions_protocol.zig");
const anthropic_messages_protocol = @import("anthropic_messages_protocol.zig");
const configured_responses = @import("configured_responses.zig");

const Allocator = std.mem.Allocator;
const max_error_body_bytes: usize = 256 * 1024;
const transfer_buffer_bytes: usize = 256 * 1024;
const send_buffer_bytes: usize = 8 * 1024;
const error_transfer_buffer_bytes: usize = 16 * 1024;
const connect_timeout_ms: i64 = 30_000;
const sessionless_header_value = "fx";
const max_extra_headers = 3;

const zen_kind: opencode_session.Kind = .zen;
const go_kind: opencode_session.Kind = .go;

pub const zen_agent_stream_provider = stream_provider.Provider{
    .context = @constCast(&zen_kind),
    .stream_fn = streamCompletion,
    .build_request_fn = buildRequestForProvider,
};

pub const go_agent_stream_provider = stream_provider.Provider{
    .context = @constCast(&go_kind),
    .stream_fn = streamCompletion,
    .build_request_fn = buildRequestForProvider,
};

fn kindOf(raw: ?*anyopaque) opencode_session.Kind {
    return opencode_models.kindFromContext(raw);
}

fn validateModel(model: []const u8) !void {
    if (model.len == 0 or model.len > 256) return error.InvalidOpenCodeModel;
    for (model) |byte| {
        if (byte <= 0x20 or byte == 0x7f) return error.InvalidOpenCodeModel;
    }
}

fn providerId(kind: opencode_session.Kind) model_provider.ProviderId {
    return if (kind == .zen) .zen else .go;
}

/// Writes the OpenCode headers other than authorization and content type into
/// `buf` and returns the used prefix. OpenCode requires a stable session id to
/// route inference requests; sessionless utility calls use a fixed fallback.
fn extraHeaders(buf: *[max_extra_headers]std.http.Header, session_id: ?[]const u8) []std.http.Header {
    var count: usize = 0;
    buf[count] = .{ .name = "accept", .value = "text/event-stream" };
    count += 1;
    buf[count] = .{ .name = "anthropic-version", .value = "2023-06-01" };
    count += 1;
    const session = if (session_id) |id| if (id.len > 0) id else sessionless_header_value else sessionless_header_value;
    buf[count] = .{ .name = "x-opencode-session", .value = session };
    count += 1;
    return buf[0..count];
}

/// The request body for `kind`'s OpenCode endpoint family. Caller owns it.
pub fn buildRequest(raw: ?*anyopaque, alloc: Allocator, request: stream_provider.RequestData) ![]u8 {
    const kind = kindOf(raw);
    try validateModel(request.model);
    if (request.budget) |budget| {
        if (budget.cancel_flag) |flag| if (flag.load(.seq_cst)) return error.Cancelled;
    }
    const model = opencode_models.stripModelPrefix(kind, request.model);
    const family = opencode_models.familyForModel(kind, model);
    var sanitized = request;
    sanitized.model = model;
    // OpenCode's endpoints take the common message and tool shape; fx's own
    // effort and fast options have no field there.
    sanitized.provider_options = .{};
    const identity = providerId(kind);
    return switch (family) {
        .responses => configured_responses.build_request(alloc, sanitized, .{
            .tool_choice_mode = .send,
            .provider = &identity,
        }),
        .messages => anthropic_messages_protocol.build_request(alloc, sanitized, .{
            .tool_choice_mode = .send,
            .provider = &identity,
        }),
        .chat_completions, .gemini => chat_completions_protocol.build_request(alloc, sanitized, .{
            .tool_choice_mode = .send,
            .provider = &identity,
        }),
    };
}

fn buildRequestForProvider(
    raw: ?*anyopaque,
    alloc: Allocator,
    request: stream_provider.RequestData,
) anyerror![]u8 {
    return buildRequest(raw, alloc, request);
}

fn streamCompletion(
    raw: ?*anyopaque,
    alloc: Allocator,
    request: stream_provider.ModelRequest,
) !stream_provider.Result {
    if (request.cancel_flag.load(.seq_cst)) return stream_provider.failResult(error.Cancelled);
    const kind = kindOf(raw);
    const expected = opencode_models.requiredSource(kind);
    if (request.credential.credentialSource() != expected) return stream_provider.failResult(error.OpenCodeCredentialRequired);
    if (request.credential.secret() == null) return stream_provider.failResult(error.OpenCodeCredentialRequired);
    validateModel(request.model) catch |err| return stream_provider.failResult(err);
    const payload = request.prepared_request_body orelse
        buildRequest(raw, alloc, request.data()) catch |err| return stream_provider.failResult(err);
    defer if (request.prepared_request_body == null) alloc.free(payload);

    var result = streamPrepared(raw, alloc, request, payload) catch |err| {
        if (request.cancel_flag.load(.seq_cst)) return stream_provider.failResult(error.Cancelled);
        if (requestDeadlineExpired(request)) return stream_provider.failResult(error.Timeout);
        request.attempt_evidence.network_failure = gateway_client.networkFailureEvidence(err, request.delivery.load());
        return err;
    };
    if (requestDeadlineExpired(request)) {
        result.deinit(alloc);
        return stream_provider.failResult(error.Timeout);
    }
    return result;
}

fn requestDeadlineExpired(request: stream_provider.ModelRequest) bool {
    const deadline = request.deadline orelse return false;
    const now = std.Io.Clock.Timestamp.now(io_mod.getIo(), .awake);
    return !std.Io.Clock.Timestamp.compare(now, .lt, deadline);
}

fn bodyStallTimeoutMs(deadline: ?std.Io.Clock.Timestamp) i64 {
    if (deadline != null) return std.math.maxInt(i64);
    return @intCast(@as(i64, 3_600) * std.time.ms_per_s);
}

fn streamPrepared(
    raw: ?*anyopaque,
    alloc: Allocator,
    request: stream_provider.ModelRequest,
    payload: []const u8,
) !stream_provider.Result {
    if (request.cancel_flag.load(.seq_cst)) return error.Cancelled;
    const kind = kindOf(raw);
    const model = opencode_models.stripModelPrefix(kind, request.model);
    const family = opencode_models.familyForModel(kind, model);
    const request_endpoint = try opencode_models.inferenceUrlAlloc(alloc, kind, model, family);
    defer alloc.free(request_endpoint);
    const credential = request.credential.secret() orelse return error.OpenCodeCredentialRequired;
    const auth_header = try alloc.print("Bearer {s}", .{credential});
    defer secret.zeroAndFree(alloc, auth_header);
    const uri = try std.Uri.parse(request_endpoint);

    var extra_headers_buf: [max_extra_headers]std.http.Header = undefined;
    const extra_headers = extraHeaders(&extra_headers_buf, request.session_id);

    var connect_deadline = std.Io.Clock.Timestamp.fromNow(io_mod.getIo(), .{
        .clock = .awake,
        .raw = .fromMilliseconds(connect_timeout_ms),
    });
    if (request.deadline) |deadline| {
        if (std.Io.Clock.Timestamp.compare(deadline, .lt, connect_deadline)) connect_deadline = deadline;
    }
    try request.admission.admit();
    var opened = try gateway_client.openBoundedPost(request.cancel_flag, connect_deadline, .{
        .uri = uri,
        .authorization = auth_header,
        .extra_headers = extra_headers,
    });
    defer opened.deinit();
    const http_request = &opened.request;
    var watch: gateway_client.ConnectionWatch = .init(.{
        .patient = true,
        .stall_timeout_ms = bodyStallTimeoutMs(request.deadline),
    });
    defer watch.stop();
    if (http_request.connection) |connection| {
        try watch.start(request.cancel_flag, request.deadline, connection.stream_writer.stream);
    }
    if (request.cancel_flag.load(.seq_cst)) return error.Cancelled;

    http_request.transfer_encoding = .{ .content_length = payload.len };
    var send_buffer: [send_buffer_bytes]u8 = undefined;
    if (!request.delivery.beginDelivery()) return error.Cancelled;
    var body_writer = try http_request.sendBodyUnflushed(&send_buffer);
    try body_writer.writer.writeAll(payload);
    try body_writer.end();
    if (http_request.connection) |connection| try connection.flush();
    if (request.cancel_flag.load(.seq_cst)) return error.Cancelled;

    if (watch.armHead()) |err| return err;
    var response = http_request.receiveHead(&.{}) catch |err| return watch.failure(err);
    request.delivery.confirmDelivery();
    if (watch.commitHead()) |err| return err;

    if (response.head.status != .ok) {
        const retry_after = gateway_client.retryAfterSeconds(response.head);
        var transfer: [error_transfer_buffer_bytes]u8 = undefined;
        defer std.crypto.secureZero(u8, &transfer);
        const reader = response.reader(&transfer);
        const body: []u8 = secret.allocRemaining(alloc, reader, .limited(max_error_body_bytes)) catch |err| switch (err) {
            error.StreamTooLong => try alloc.dupe(u8, "OpenCode error response exceeded the local limit"),
            else => return watch.failure(err),
        };
        const kind_failure = gateway_client.httpFailureKind(
            alloc,
            stream_provider.FailureKind.fromHttpStatus(response.head.status),
            body,
        );
        return .{ .failed = .{
            .kind = kind_failure,
            .http_status = response.head.status,
            .detail = try chat_completions_protocol.redactOwnedErrorBody(alloc, body, credential),
            .retry_after_seconds = retry_after,
            .ownership = .owned,
        } };
    }

    var transfer_buffer: [transfer_buffer_bytes]u8 = undefined;
    defer std.crypto.secureZero(u8, &transfer_buffer);
    const reader = response.reader(&transfer_buffer);
    const progress: ?@import("sse.zig").Progress = watch.progress();
    const consumed = switch (family) {
        .chat_completions, .gemini => blk: {
            var limits: chat_completions_protocol.Limits = .{};
            if (request.content_capture_limit) |limit| limits.content_bytes = @min(limit, limits.content_bytes);
            break :blk chat_completions_protocol.consume_stream(
                alloc,
                reader,
                request.data(),
                limits,
                request.events,
                request.cancel_flag,
                progress,
            );
        },
        .messages => blk: {
            var limits: anthropic_messages_protocol.Limits = .{};
            if (request.content_capture_limit) |limit| limits.content_bytes = @min(limit, limits.content_bytes);
            break :blk anthropic_messages_protocol.consume_stream(
                alloc,
                reader,
                request.data(),
                limits,
                request.events,
                request.cancel_flag,
                progress,
            );
        },
        .responses => configured_responses.consume(
            alloc,
            reader,
            request,
            progress,
            &.{credential},
        ),
    } catch |err| return watch.failure(err);
    return finishConsumedStream(alloc, consumed, watch.finish(), credential);
}

fn finishConsumedStream(
    alloc: Allocator,
    consumed: stream_provider.Result,
    watch_error: ?anyerror,
    credential: []const u8,
) anyerror!stream_provider.Result {
    var result = consumed;
    if (watch_error) |err| {
        result.deinit(alloc);
        return err;
    }
    if (result == .failed) {
        if (result.failed.detail) |detail| {
            result.failed.detail = null;
            result.failed.detail = chat_completions_protocol.redactOwnedErrorBody(alloc, detail, credential) catch |err| {
                result.deinit(alloc);
                return err;
            };
        }
    }
    return result;
}

test "OpenCode inference headers carry a stable session id" {
    var buf: [max_extra_headers]std.http.Header = undefined;
    const with_session = extraHeaders(&buf, "session-123");
    try std.testing.expectEqualStrings("session-123", headerValue(with_session, "x-opencode-session").?);
    const absent = extraHeaders(&buf, null);
    try std.testing.expectEqualStrings(sessionless_header_value, headerValue(absent, "x-opencode-session").?);
    const empty = extraHeaders(&buf, "");
    try std.testing.expectEqualStrings(sessionless_header_value, headerValue(empty, "x-opencode-session").?);
}

fn headerValue(headers: []const std.http.Header, name: []const u8) ?[]const u8 {
    for (headers) |header| if (std.ascii.eqlIgnoreCase(header.name, name)) return header.value;
    return null;
}

test "OpenCode chat payload includes stream, model and provider-native tool shape" {
    const alloc = std.testing.allocator;
    const messages = [_]types.ChatMessage{.{
        .role = .user,
        .content = "hi",
    }};
    const payload = try buildRequest(
        @constCast(&zen_kind),
        alloc,
        .{
            .model = "opencode/kimi-k3",
            .messages = &messages,
            .tool_choice = .auto,
            .provider_options = .{},
        },
    );
    defer alloc.free(payload);
    try std.testing.expect(std.mem.find(u8, payload, "\"stream\":true") != null);
    try std.testing.expect(std.mem.find(u8, payload, "\"model\":\"kimi-k3\"") != null);
}

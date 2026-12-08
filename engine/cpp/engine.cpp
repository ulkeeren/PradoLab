// cppeng is the C++ engine of the TG-42 language comparison: the same hot path as cmd/goeng (read a bookTicker,
// parse bid/ask to fixed point, strategy, risk, build and HMAC-SHA256 sign a Binance WS API order.place, send it),
// over a hand-written WebSocket client on blocking Winsock. Acks are read on a second thread.
//
//	cppeng [ws://127.0.0.1:9100/stream] [ws://127.0.0.1:9100/ws-api]
#include <winsock2.h>
#include <ws2tcpip.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <thread>
#include <vector>

using i64 = int64_t;
constexpr std::string_view apiKey = "benchkey", secret = "benchsecret"; // the mock's test credentials
constexpr i64 scale = 100'000'000, qty = 100'000, maxPos = 5 * qty, maxNotional = 1'000 * scale;

[[noreturn]] static void die(const char* what) {
    fprintf(stderr, "cppeng: %s (wsa %d)\n", what, WSAGetLastError());
    exit(1);
}

// ---- SHA-256 (FIPS 180-4) and HMAC with the key pads hashed once ----
struct Sha256 {
    uint32_t h[8];
    uint8_t blk[64];
    uint64_t len = 0;
    static constexpr uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    Sha256() {
        static constexpr uint32_t iv[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                           0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
        memcpy(h, iv, sizeof h);
    }
    static uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t* p) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) w[i] = uint32_t(p[4 * i]) << 24 | p[4 * i + 1] << 16 | p[4 * i + 2] << 8 | p[4 * i + 3];
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t t1 = hh + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            uint32_t t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    void update(const void* data, size_t n) {
        auto p = static_cast<const uint8_t*>(data);
        while (n) {
            size_t off = len % 64, k = std::min(n, 64 - off);
            memcpy(blk + off, p, k);
            len += k; p += k; n -= k;
            if (len % 64 == 0) block(blk);
        }
    }
    void final(uint8_t out[32]) {
        uint64_t bits = len * 8;
        uint8_t pad = 0x80, zero = 0;
        update(&pad, 1);
        while (len % 64 != 56) update(&zero, 1);
        uint8_t L[8];
        for (int i = 0; i < 8; i++) L[i] = uint8_t(bits >> (56 - 8 * i));
        update(L, 8);
        for (int i = 0; i < 8; i++) for (int j = 0; j < 4; j++) out[4 * i + j] = uint8_t(h[i] >> (24 - 8 * j));
    }
};

struct Hmac {
    Sha256 inner, outer; // states after absorbing key^ipad / key^opad
    explicit Hmac(std::string_view key) { // shortcut: keys over 64 bytes are not hashed first; ours is 11
        uint8_t ip[64] = {}, op[64] = {};
        memcpy(ip, key.data(), key.size());
        memcpy(op, key.data(), key.size());
        for (int i = 0; i < 64; i++) ip[i] ^= 0x36, op[i] ^= 0x5c;
        inner.update(ip, 64);
        outer.update(op, 64);
    }
    void sign(const char* msg, size_t n, char hex[64]) const {
        Sha256 i = inner, o = outer;
        uint8_t d[32];
        i.update(msg, n);
        i.final(d);
        o.update(d, 32);
        o.final(d);
        static constexpr char hx[] = "0123456789abcdef";
        for (int k = 0; k < 32; k++) hex[2 * k] = hx[d[k] >> 4], hex[2 * k + 1] = hx[d[k] & 15];
    }
};

// ---- minimal WebSocket client: blocking socket, no extensions, no fragmentation ----
struct Ws {
    SOCKET s;
    char rbuf[1 << 16];
    size_t rpos = 0, rend = 0;
    std::vector<char> wbuf = std::vector<char>(4096);

    void fill() {
        if (rpos == rend) rpos = rend = 0;
        else if (rend == sizeof rbuf) { memmove(rbuf, rbuf + rpos, rend - rpos); rend -= rpos; rpos = 0; }
        int k = recv(s, rbuf + rend, int(sizeof rbuf - rend), 0);
        if (k <= 0) throw 0; // peer closed or reset
        rend += k;
    }
    void need(size_t n) { while (rend - rpos < n) fill(); }

    Ws(const char* url) {
        // ws://host:port/path
        if (strncmp(url, "ws://", 5)) die("only ws:// urls");
        const char* hp = url + 5;
        const char* path = strchr(hp, '/');
        if (!path) path = "/";
        std::string_view hostport(hp, path - hp);
        auto colon = hostport.find(':');
        char host[256], port[16] = "80";
        snprintf(host, sizeof host, "%.*s", int(colon == hostport.npos ? hostport.size() : colon), hostport.data());
        if (colon != hostport.npos) snprintf(port, sizeof port, "%.*s", int(hostport.size() - colon - 1), hostport.data() + colon + 1);
        addrinfo hints{}, *ai;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(host, port, &hints, &ai)) die("resolve");
        s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == INVALID_SOCKET || connect(s, ai->ai_addr, int(ai->ai_addrlen))) die("connect");
        freeaddrinfo(ai);
        BOOL one = TRUE;
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof one);
        char req[1024];
        int n = snprintf(req, sizeof req,
                         "GET %s HTTP/1.1\r\nHost: %.*s\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                         "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
                         path, int(hostport.size()), hostport.data());
        sendAll(req, n);
        // read the response headers; frames may follow in the same segment and stay in rbuf
        for (;;) {
            std::string_view got(rbuf, rend);
            if (auto e = got.find("\r\n\r\n"); e != got.npos) {
                if (got.substr(0, 12) != "HTTP/1.1 101") die("upgrade refused");
                rpos = e + 4;
                break;
            }
            try { fill(); } catch (int) { die("handshake"); }
        }
    }
    void sendAll(const char* p, size_t n) {
        while (n) {
            int k = send(s, p, int(n), 0);
            if (k <= 0) die("send");
            p += k; n -= k;
        }
    }
    // writeText sends one masked text frame. shortcut: payloads up to 64 KiB (16-bit length), enough for orders.
    void writeText(const char* p, size_t n) {
        char* f = wbuf.data();
        size_t h = 0;
        f[h++] = char(0x81);
        if (n < 126) f[h++] = char(0x80 | n);
        else { f[h++] = char(0x80 | 126); f[h++] = char(n >> 8); f[h++] = char(n); }
        static constexpr uint8_t mask[4] = {0x12, 0x34, 0x56, 0x78}; // fixed: a client mask only has to exist
        memcpy(f + h, mask, 4);
        h += 4;
        for (size_t i = 0; i < n; i++) f[h + i] = char(p[i] ^ mask[i & 3]);
        sendAll(f, h + n);
    }
    // next returns the payload of the next text/binary frame (valid until the next call); false on close.
    // shortcut: assumes FIN on every frame (gorilla's WriteMessage never fragments); ping/pong are skipped.
    bool next(const char*& p, size_t& n) {
        try {
            for (;;) {
                need(2);
                auto b = reinterpret_cast<uint8_t*>(rbuf + rpos);
                int op = b[0] & 15;
                bool masked = b[1] & 0x80;
                uint64_t len = b[1] & 127;
                size_t h = 2;
                if (len == 126) { need(4); len = uint64_t(b[2]) << 8 | b[3]; h = 4; }
                else if (len == 127) { need(10); len = 0; for (int i = 0; i < 8; i++) len = len << 8 | b[2 + i]; h = 10; }
                if (masked) h += 4; // servers never mask; just skip it to be safe
                if (h + len > sizeof rbuf) die("frame too large");
                need(h + len);
                p = rbuf + rpos + h;
                n = len;
                rpos += h + len;
                if (op == 8) return false;
                if (op == 1 || op == 2 || op == 0) return true;
            }
        } catch (int) {
            return false;
        }
    }
};

// ---- engine ----
static std::atomic<i64> reserved{0}; // position if every order in flight filled

// field parses the decimal string after key (e.g. "b":"97000.10") into 1e-8 units.
static bool field(std::string_view msg, std::string_view key, i64& out) {
    auto i = msg.find(key);
    if (i == msg.npos) return false;
    i64 v = 0, frac = 0;
    bool dot = false;
    for (size_t j = i + key.size(); j < msg.size(); j++) {
        char c = msg[j];
        if (c >= '0' && c <= '9') { v = v * 10 + (c - '0'); if (dot) frac++; }
        else if (c == '.') dot = true;
        else if (c == '"') { for (; frac < 8; frac++) v *= 10; out = v; return true; }
        else return false;
    }
    return false;
}

static char* putInt(char* b, i64 v) {
    char t[24];
    int k = 0;
    bool neg = v < 0;
    uint64_t u = neg ? uint64_t(-v) : uint64_t(v);
    do t[k++] = char('0' + u % 10), u /= 10; while (u);
    if (neg) *b++ = '-';
    while (k) *b++ = t[--k];
    return b;
}
static char* putStr(char* b, std::string_view s) { memcpy(b, s.data(), s.size()); return b + s.size(); }

// putFixed writes 1e-8 units as a decimal with the trailing zeros cut ("97000.1", "0.001").
static char* putFixed(char* b, i64 v) {
    b = putInt(b, v / scale);
    i64 f = v % scale;
    if (f == 0) return b;
    char d[8];
    for (int k = 7; k >= 0; k--) d[k] = char('0' + f % 10), f /= 10;
    int end = 8;
    while (d[end - 1] == '0') end--;
    *b++ = '.';
    return putStr(b, {d, size_t(end)});
}

struct Engine {
    Ws* api;
    Hmac mac{secret};
    i64 prevMid = 0, nextID = 0;
    char query[256], order[512], sig[64];

    // onTick runs the strategy on one bookTicker and sends at most one order; true when it sent one.
    bool onTick(std::string_view msg) {
        i64 bid, ask;
        if (!field(msg, "\"b\":\"", bid) || !field(msg, "\"a\":\"", ask)) return false;
        i64 mid = bid + ask, prev = prevMid; // twice the mid; only its direction matters
        prevMid = mid;
        if (prev == 0 || mid == prev) return false;
        std::string_view side = "BUY";
        i64 px = ask, sgn = qty;
        if (mid < prev) side = "SELL", px = bid, sgn = -qty;
        if (i64 r = reserved.load() + sgn; r > maxPos || r < -maxPos || px * qty / scale > maxNotional) return false;
        reserved.fetch_add(sgn);
        send(side, px);
        return true;
    }

    void send(std::string_view side, i64 px) {
        nextID++;
        i64 ts = std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::system_clock::now().time_since_epoch()).count();
        char* q = query;
        q = putStr(q, "apiKey=benchkey&newClientOrderId=");
        *q++ = side[0]; // B or S: the ack names the clientOrderId, so it tells which reservation to release
        q = putInt(q, nextID);
        q = putStr(q, "&price=");
        q = putFixed(q, px);
        q = putStr(q, "&quantity=");
        q = putFixed(q, qty);
        q = putStr(q, "&side=");
        q = putStr(q, side);
        q = putStr(q, "&symbol=BTCUSDT&timeInForce=IOC&timestamp=");
        q = putInt(q, ts);
        q = putStr(q, "&type=LIMIT");
        mac.sign(query, q - query, sig);

        char* o = order;
        o = putStr(o, R"({"id":")");
        o = putInt(o, nextID);
        o = putStr(o, R"(","method":"order.place","params":{"apiKey":"benchkey","newClientOrderId":")");
        *o++ = side[0];
        o = putInt(o, nextID);
        o = putStr(o, R"(","price":")");
        o = putFixed(o, px);
        o = putStr(o, R"(","quantity":")");
        o = putFixed(o, qty);
        o = putStr(o, R"(","side":")");
        o = putStr(o, side);
        o = putStr(o, R"(","symbol":"BTCUSDT","timeInForce":"IOC","timestamp":)");
        o = putInt(o, ts);
        o = putStr(o, R"(,"type":"LIMIT","signature":")");
        o = putStr(o, {sig, 64});
        o = putStr(o, R"("}})");
        api->writeText(order, o - order);
    }
};

// acks reads order answers; an IOC that expired unfilled gives its reserved position back.
static void acks(Ws* api) {
    const char* p;
    size_t n;
    while (api->next(p, n)) {
        std::string_view m(p, n);
        if (m.find(R"("status":"EXPIRED")") == m.npos) continue;
        if (m.find(R"("clientOrderId":"B)") != m.npos) reserved.fetch_sub(qty);
        else if (m.find(R"("clientOrderId":"S)") != m.npos) reserved.fetch_add(qty);
    }
}

static void report(std::vector<i64>& lat) {
    if (lat.empty()) { puts(R"({"internal":true,"n":0})"); return; }
    std::sort(lat.begin(), lat.end());
    auto q = [&](double p) { return double(lat[size_t(p * double(lat.size() - 1))]) / 1e3; };
    printf("{\"internal\":true,\"n\":%zu,\"p50_us\":%.2f,\"p99_us\":%.2f,\"p999_us\":%.2f,\"max_us\":%.2f}\n",
           lat.size(), q(.5), q(.99), q(.999), q(1));
}

int main(int argc, char** argv) {
    WSADATA wd;
    if (WSAStartup(MAKEWORD(2, 2), &wd)) die("WSAStartup");
    const char* mdURL = argc > 1 ? argv[1] : "ws://127.0.0.1:9100/stream";
    const char* apiURL = argc > 2 ? argv[2] : "ws://127.0.0.1:9100/ws-api";

    static Ws md(mdURL), api(apiURL); // static: 64 KiB read buffers stay off the stack
    static Engine e{&api};
    std::vector<i64> lat;
    lat.reserve(1 << 20);
    std::thread(acks, &api).detach();

    const char* p;
    size_t n;
    while (md.next(p, n)) { // the mock closes the stream when it is done
        auto t0 = std::chrono::steady_clock::now();
        if (e.onTick({p, n}))
            lat.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    report(lat);
    fflush(stdout);
    _exit(0); // don't wait for the ack thread
}

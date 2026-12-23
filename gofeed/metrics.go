package main

// An optional Prometheus text endpoint (--metrics-addr, loopback or home LAN) for the feed health dashboard (TG-48):
// per connection msg/s, wire bytes, lag p50/p99, ping round trip, TCP stats, gaps and reconnects.

import (
	"context"
	"fmt"
	"io"
	"log"
	"math"
	"net"
	"net/http"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

var metricsOn atomic.Bool // set before the shards start when --metrics-addr is given

// countingConn counts the bytes read off the wire: TLS records of compressed frames, what the home line carries.
type countingConn struct {
	net.Conn
	n *atomic.Int64
}

func (c countingConn) Read(p []byte) (int, error) {
	n, err := c.Conn.Read(p)
	c.n.Add(int64(n))
	return n, err
}

// dial is the websocket dialer's TCP dial: it keeps the raw connection for its TCP stats and counts its bytes.
func (s *Shard) dial(ctx context.Context, network, addr string) (net.Conn, error) {
	c, err := (&net.Dialer{Timeout: 15 * time.Second, KeepAlive: 30 * time.Second}).DialContext(ctx, network, addr)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	s.tcp = c
	s.mu.Unlock()
	return countingConn{c, &s.bytes}, nil
}

func (s *Shard) tcpStats() (tcpStats, bool) {
	s.mu.Lock()
	c := s.tcp
	s.mu.Unlock()
	if c == nil {
		return tcpStats{}, false
	}
	return tcpInfo(c)
}

// tcpStats is the part of Windows' TCP_INFO the dashboard shows. Counters are per TCP connection: they restart at 0
// after a reconnect, which Prometheus' rate() treats as a counter reset.
type tcpStats struct {
	rttMs, minRttMs              float64
	rcvWnd                       uint64
	bytesReordered, bytesRetrans uint64
	timeoutEpisodes, dupAcksIn   uint64
}

// window is one metrics interval: msg/s and lag percentiles of one connection, or of all of them.
type window struct{ rate, p50, p99 float64 }

type metrics struct {
	mu      sync.Mutex
	all     window
	per     map[*Shard]window
	last    map[*Shard]int64
	lastAll int64
	lastT   time.Time
}

func newMetrics() *metrics {
	return &metrics{per: map[*Shard]window{}, last: map[*Shard]int64{}, lastT: time.Now()}
}

// tick closes the current window: it drains the lag samples metrics collected since the last tick.
func (m *metrics) tick(list []*Shard, msgs int64) {
	m.mu.Lock()
	defer m.mu.Unlock()
	now := time.Now()
	dt := now.Sub(m.lastT).Seconds()
	if dt <= 0 {
		return
	}
	var all []float64
	for _, sh := range list {
		sh.lagMu.Lock()
		l := sh.mlag
		sh.mlag = nil
		sh.lagMu.Unlock()
		slices.Sort(l)
		n := sh.msgs.Load()
		m.per[sh] = window{float64(n-m.last[sh]) / dt, pctOrNaN(l, 0.5), pctOrNaN(l, 0.99)}
		m.last[sh] = n
		all = append(all, l...)
	}
	slices.Sort(all)
	m.all = window{float64(msgs-m.lastAll) / dt, pctOrNaN(all, 0.5), pctOrNaN(all, 0.99)}
	m.lastAll, m.lastT = msgs, now
}

func pctOrNaN(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return math.NaN() // no trades in the window: no lag to report, not a lag of 0
	}
	return pct(sorted, q)
}

// feedState is what the endpoint reports besides the shards.
type feedState struct {
	st              *Stats
	written, failed *atomic.Int64
	queue           func() int
	symbols         *atomic.Int64
	shards          func() []*Shard
}

// write renders the Prometheus text exposition format.
func (m *metrics) write(w io.Writer, fs feedState) {
	list := fs.shards()
	m.mu.Lock()
	all, per := m.all, map[*Shard]window{}
	for k, v := range m.per {
		per[k] = v
	}
	m.mu.Unlock()
	tcp := make([]tcpStats, len(list))
	tcpOK := make([]bool, len(list))
	for i, sh := range list {
		tcp[i], tcpOK[i] = sh.tcpStats()
	}

	fam := func(name, typ, help string) { fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s %s\n", name, help, name, typ) }
	num := func(v float64) string { return strconv.FormatFloat(v, 'g', -1, 64) }
	one := func(name, typ, help string, v float64) { fam(name, typ, help); fmt.Fprintf(w, "%s %s\n", name, num(v)) }
	// each shard's sample, skipping NaN (no data in the window, no pong yet, no TCP stats)
	each := func(name, typ, help string, f func(i int, sh *Shard) float64) {
		fam(name, typ, help)
		for i, sh := range list {
			if v := f(i, sh); !math.IsNaN(v) {
				fmt.Fprintf(w, "%s{shard=\"%d\"} %s\n", name, sh.id, num(v))
			}
		}
	}

	one("gofeed_messages_total", "counter", "aggTrade messages received", float64(fs.st.msgs.Load()))
	one("gofeed_recorded_total", "counter", "trades written to the WAL", float64(fs.written.Load()))
	one("gofeed_failed_total", "counter", "trades that could not be written", float64(fs.failed.Load()))
	one("gofeed_gaps_total", "counter", "aggTrade id holes (missed trades), all connections", float64(fs.st.gaps.Load()))
	one("gofeed_reconnects_total", "counter", "dropped connections, all of them", float64(fs.st.reconnects.Load()))
	one("gofeed_bad_messages_total", "counter", "messages that did not parse", float64(fs.st.badMsgs.Load()))
	one("gofeed_queue", "gauge", "trades waiting for the WAL writer", float64(fs.queue()))
	one("gofeed_symbols", "gauge", "symbols tracked", float64(fs.symbols.Load()))
	one("gofeed_clock_offset_ms", "gauge", "Binance clock minus local clock, ms", fs.st.offset())

	fam("gofeed_msgs_per_s", "gauge", "aggTrade messages per second over the last metrics window")
	fmt.Fprintf(w, "gofeed_msgs_per_s{shard=\"all\"} %s\n", num(all.rate))
	for _, sh := range list {
		fmt.Fprintf(w, "gofeed_msgs_per_s{shard=\"%d\"} %s\n", sh.id, num(per[sh].rate))
	}
	for _, q := range []struct {
		name string
		f    func(window) float64
	}{{"gofeed_lag_p50_ms", func(x window) float64 { return x.p50 }}, {"gofeed_lag_p99_ms", func(x window) float64 { return x.p99 }}} {
		fam(q.name, "gauge", "receive time minus Binance event time (clock corrected), ms, last metrics window")
		if v := q.f(all); !math.IsNaN(v) {
			fmt.Fprintf(w, "%s{shard=\"all\"} %s\n", q.name, num(v))
		}
		for _, sh := range list {
			if v := q.f(per[sh]); !math.IsNaN(v) {
				fmt.Fprintf(w, "%s{shard=\"%d\"} %s\n", q.name, sh.id, num(v))
			}
		}
	}

	each("gofeed_shard_messages_total", "counter", "aggTrade messages received on this connection",
		func(_ int, sh *Shard) float64 { return float64(sh.msgs.Load()) })
	each("gofeed_shard_bytes_total", "counter", "bytes read off the wire (TLS, compressed) on this connection",
		func(_ int, sh *Shard) float64 { return float64(sh.bytes.Load()) })
	each("gofeed_shard_gaps_total", "counter", "aggTrade id holes on this connection",
		func(_ int, sh *Shard) float64 { return float64(sh.gaps.Load()) })
	each("gofeed_shard_reconnects_total", "counter", "times this connection dropped",
		func(_ int, sh *Shard) float64 { return float64(sh.reconnects.Load()) })
	each("gofeed_shard_connected", "gauge", "1 while the connection is up",
		func(_ int, sh *Shard) float64 { return b2f(sh.connected.Load()) })
	each("gofeed_shard_symbols", "gauge", "symbols on this connection",
		func(_ int, sh *Shard) float64 { return float64(len(sh.list())) })
	each("gofeed_ping_rtt_ms", "gauge", "our websocket ping -> Binance's pong, ms: queued data delays the pong",
		func(_ int, sh *Shard) float64 {
			if ns := sh.pingNs.Load(); ns > 0 {
				return float64(ns) / 1e6
			}
			return math.NaN()
		})
	tcpFam := func(name, typ, help string, f func(tcpStats) float64) {
		each(name, typ, help, func(i int, _ *Shard) float64 {
			if !tcpOK[i] {
				return math.NaN()
			}
			return f(tcp[i])
		})
	}
	tcpFam("gofeed_tcp_rtt_ms", "gauge", "TCP smoothed round trip time, ms", func(t tcpStats) float64 { return t.rttMs })
	tcpFam("gofeed_tcp_min_rtt_ms", "gauge", "TCP minimum round trip time, ms", func(t tcpStats) float64 { return t.minRttMs })
	tcpFam("gofeed_tcp_rcv_wnd_bytes", "gauge", "TCP receive window we advertise", func(t tcpStats) float64 { return float64(t.rcvWnd) })
	tcpFam("gofeed_tcp_bytes_reordered_total", "counter", "bytes that arrived out of order (a lost packet ahead of them)",
		func(t tcpStats) float64 { return float64(t.bytesReordered) })
	tcpFam("gofeed_tcp_bytes_retrans_total", "counter", "bytes we sent again", func(t tcpStats) float64 { return float64(t.bytesRetrans) })
	tcpFam("gofeed_tcp_timeout_episodes_total", "counter", "retransmission timeouts on our side",
		func(t tcpStats) float64 { return float64(t.timeoutEpisodes) })
	tcpFam("gofeed_tcp_dup_acks_in_total", "counter", "duplicate ACKs received", func(t tcpStats) float64 { return float64(t.dupAcksIn) })
}

func b2f(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

// localOnly refuses any --metrics-addr that is not this machine or the home network (the Raspberry Pi scrapes it
// over the LAN): no wildcard, no public address.
func localOnly(addr string) error {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return err
	}
	if ip := net.ParseIP(host); host == "localhost" || ip != nil && (ip.IsLoopback() || ip.IsPrivate()) {
		return nil
	}
	return fmt.Errorf("--metrics-addr must be a loopback or private LAN address such as 192.168.1.2:9101, got %q", addr)
}

// serveMetrics runs the endpoint until ctx ends; a failure to listen is logged, not fatal: recording goes on.
func serveMetrics(ctx context.Context, addr string, m *metrics, fs feedState) {
	mux := http.NewServeMux()
	mux.HandleFunc("/metrics", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		m.write(w, fs)
	})
	srv := &http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	go func() { <-ctx.Done(); srv.Close() }()
	log.Printf("metrics on http://%s/metrics", addr)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Printf("metrics endpoint: %v", err)
	}
}

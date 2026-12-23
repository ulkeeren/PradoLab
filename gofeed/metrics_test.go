package main

import (
	"bytes"
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

func TestLocalOnly(t *testing.T) {
	for _, a := range []string{"127.0.0.1:9101", "localhost:9101", "[::1]:9101", "192.168.1.2:9101", "10.0.0.5:9101"} {
		if err := localOnly(a); err != nil {
			t.Errorf("%s refused: %v", a, err)
		}
	}
	for _, a := range []string{"0.0.0.0:9101", ":9101", "[::]:9101", "8.8.8.8:9101", "9101"} {
		if localOnly(a) == nil {
			t.Errorf("%s accepted", a)
		}
	}
}

// A shard against a fake Binance that sends trades and answers pings: the endpoint reports its wire bytes, ping
// round trip, lag and msg/s; TCP stats come from SIO_TCP_INFO on Windows.
func TestShardMetrics(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&websocket.Upgrader{EnableCompression: true}).Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer c.Close()
		now := time.Now().UnixMilli()
		for i := range 50 {
			msg := fmt.Sprintf(`{"stream":"btcusdt@aggTrade","data":{"e":"aggTrade","E":%d,"s":"BTCUSDT","a":%d,"p":"100.5","q":"0.1","f":1,"l":1,"T":%d,"m":false}}`,
				now, 1000+i+i/40, now) // one hole at i=40
			if c.WriteMessage(websocket.TextMessage, []byte(msg)) != nil {
				return
			}
		}
		for { // the default ping handler answers our pings with a pong carrying the same payload
			if _, _, err := c.ReadMessage(); err != nil {
				return
			}
		}
	}))
	oldBase, oldPing := wsBase, pingEvery
	wsBase = "ws" + strings.TrimPrefix(srv.URL, "http") + "/stream?streams="
	pingEvery = 50 * time.Millisecond
	metricsOn.Store(true)

	ctx, cancel := context.WithCancel(context.Background())
	sh, st, out := newShard(0, []string{"BTCUSDT"}), &Stats{}, make(chan Trade, 100)
	done := make(chan struct{})
	go func() { sh.run(ctx, out, st); close(done) }()
	t.Cleanup(func() {
		cancel()
		<-done
		srv.Close()
		wsBase, pingEvery = oldBase, oldPing
		metricsOn.Store(false)
	})

	deadline := time.Now().Add(5 * time.Second)
	for (st.msgs.Load() < 50 || sh.pingNs.Load() == 0) && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if st.msgs.Load() != 50 || sh.pingNs.Load() == 0 {
		t.Fatalf("msgs %d, ping %d ns", st.msgs.Load(), sh.pingNs.Load())
	}
	if sh.bytes.Load() < 1000 {
		t.Fatalf("wire bytes %d for 50 trades", sh.bytes.Load())
	}

	m := newMetrics()
	m.tick([]*Shard{sh}, st.msgs.Load())
	var buf bytes.Buffer
	var written, failed, nsym atomic.Int64
	m.write(&buf, feedState{st: st, written: &written, failed: &failed, queue: func() int { return 3 }, symbols: &nsym,
		shards: func() []*Shard { return []*Shard{sh} }})
	text := buf.String()
	for _, want := range []string{
		"# TYPE gofeed_shard_bytes_total counter\n", `gofeed_shard_bytes_total{shard="0"} `,
		`gofeed_ping_rtt_ms{shard="0"} `, `gofeed_lag_p99_ms{shard="0"} `, `gofeed_lag_p50_ms{shard="all"} `,
		`gofeed_msgs_per_s{shard="all"} `, "gofeed_queue 3\n", `gofeed_shard_gaps_total{shard="0"} 1` + "\n",
		"gofeed_messages_total 50\n", `gofeed_shard_connected{shard="0"} 1` + "\n",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("missing %q in\n%s", want, text)
		}
	}
	if runtime.GOOS == "windows" && !strings.Contains(text, `gofeed_tcp_bytes_reordered_total{shard="0"} `) {
		t.Errorf("no TCP stats in\n%s", text)
	}
	if strings.Contains(text, "NaN") {
		t.Errorf("NaN samples must be skipped:\n%s", text)
	}
}

// Without --metrics-addr nothing drains mlag, so handle() must not fill it.
func TestNoMetricsNoBuffer(t *testing.T) {
	sh, st := newShard(0, []string{"BTCUSDT"}), &Stats{}
	out := make(chan Trade, 1)
	sh.handle([]byte(`{"data":{"e":"aggTrade","E":1,"s":"BTCUSDT","a":1,"p":"1","q":"1","f":1,"l":1,"T":1,"m":false}}`), out, st)
	if len(sh.mlag) != 0 || len(sh.lag) != 1 {
		t.Fatalf("mlag %d lag %d", len(sh.mlag), len(sh.lag))
	}
}

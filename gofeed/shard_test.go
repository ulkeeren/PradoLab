package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
)

func loads(groups [][]string, w func(string) float64) []float64 {
	out := make([]float64, len(groups))
	for i, g := range groups {
		for _, s := range g {
			out[i] += w(s)
		}
	}
	return out
}

// 769 symbols with Zipf-like weights, like the real universe: the old contiguous slices put ~80% of the load on
// shard 0; the balanced spread keeps every connection within 1% of the others.
func TestSpreadBalances(t *testing.T) {
	var syms []string
	w := map[string]float64{}
	for i := range 769 {
		s := "S" + string(rune('A'+i%26)) + strings.Repeat("X", i/26)
		syms = append(syms, s)
		w[s] = 1000 / float64(i+1)
	}
	weight := func(s string) float64 { return w[s] }
	groups := spread(nil, syms, weight, 200)
	if len(groups) != 4 {
		t.Fatalf("%d groups, want 4", len(groups))
	}
	var all []string
	for _, g := range groups {
		if len(g) > 200 {
			t.Fatalf("group of %d > perConn", len(g))
		}
		all = append(all, g...)
	}
	slices.Sort(all)
	want := slices.Clone(syms)
	slices.Sort(want)
	if !slices.Equal(all, want) {
		t.Fatal("every symbol must be on exactly one shard")
	}
	l := loads(groups, weight)
	if lo, hi := slices.Min(l), slices.Max(l); hi/lo > 1.01 {
		t.Fatalf("shard loads %v: max/min %.3f", l, hi/lo)
	}
}

// A refresh adds to live shards without moving their symbols: the lightest shard with room takes each new symbol,
// a dropped symbol frees load and room, and only when every connection is full does a new one start.
func TestSpreadRefresh(t *testing.T) {
	w := map[string]float64{"A": 10, "B": 1, "C": 5, "D": 3, "E": 1, "F": 1, "G": 1}
	weight := func(s string) float64 { return w[s] }
	shards := []*Shard{newShard(0, []string{"A"}), newShard(1, []string{"B"})}

	if fresh := spread(shards, []string{"C"}, weight, 2); fresh != nil {
		t.Fatalf("new shards %v", fresh)
	}
	if !slices.Equal(shards[0].list(), []string{"A"}) || !slices.Equal(shards[1].list(), []string{"B", "C"}) {
		t.Fatalf("after +C: %v %v", shards[0].list(), shards[1].list())
	}

	fresh := spread(shards, []string{"D", "E", "F"}, weight, 2) // room for one: D (heaviest) to shard 0
	if !slices.Equal(shards[0].list(), []string{"A", "D"}) || !reflect.DeepEqual(fresh, [][]string{{"E", "F"}}) {
		t.Fatalf("after +D,E,F: %v, new %v", shards[0].list(), fresh)
	}

	shards[0].drop(map[string]bool{"A": true})
	spread(shards, []string{"G"}, weight, 2)
	if !slices.Equal(shards[0].list(), []string{"D", "G"}) {
		t.Fatalf("after -A +G: %v", shards[0].list())
	}
}

// fakeBinance serves websocket connections like Binance's combined stream and reports, in order: each connection's
// streams, every request it receives, and "closed" when the client goes away. onMsg may answer a request and returns
// true to hang up. Compression is negotiated, so the client's requests arrive as compressed frames. With hold set,
// every handshake waits for it: the shard is still dialing.
func fakeBinance(t *testing.T, hold <-chan struct{}, onMsg func(c *websocket.Conn, msg string) bool) (seen chan string, expect func(string)) {
	seen = make(chan string, 64)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.Contains(r.Header.Get("Sec-WebSocket-Extensions"), "permessage-deflate") {
			t.Error("client did not offer compression")
		}
		seen <- r.URL.Query().Get("streams")
		if hold != nil {
			<-hold
		}
		c, err := (&websocket.Upgrader{EnableCompression: true}).Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer c.Close()
		for {
			_, msg, err := c.ReadMessage()
			if err != nil {
				seen <- "closed"
				return
			}
			m := strings.TrimSpace(string(msg)) // WriteJSON ends with a newline
			seen <- m
			if onMsg(c, m) {
				return
			}
		}
	}))
	old := wsBase
	wsBase = "ws" + strings.TrimPrefix(srv.URL, "http") + "/stream?streams="
	t.Cleanup(func() { wsBase = old; srv.Close() })
	return seen, func(want string) {
		t.Helper()
		select {
		case got := <-seen:
			if got != want {
				t.Fatalf("got %s, want %s", got, want)
			}
		case <-time.After(5 * time.Second):
			t.Fatalf("timed out waiting for %s", want)
		}
	}
}

func runShard(t *testing.T, syms ...string) *Shard {
	ctx, cancel := context.WithCancel(context.Background())
	sh := newShard(0, syms)
	done := make(chan struct{})
	go func() { sh.run(ctx, make(chan Trade, 1), &Stats{}); close(done) }()
	t.Cleanup(func() { cancel(); <-done }) // before the server closes: cleanups run last-in first-out
	return sh
}

// add and drop change a live connection's streams with (UN)SUBSCRIBE instead of reconnecting; a shard whose
// symbols were all dropped idles and connects again when a refresh gives it new ones.
func TestShardLiveSubscribe(t *testing.T) {
	_, expect := fakeBinance(t, nil, func(_ *websocket.Conn, msg string) bool {
		return strings.Contains(msg, "UNSUBSCRIBE") // drop the connection: the shard reconnects with what it has left
	})
	sh := runShard(t, "BTCUSDT")
	expect("btcusdt@aggTrade")
	for !sh.connected.Load() {
		time.Sleep(time.Millisecond)
	}
	sh.add([]string{"ETHUSDT"})
	expect(`{"id":1,"method":"SUBSCRIBE","params":["ethusdt@aggTrade"]}`)
	sh.drop(map[string]bool{"BTCUSDT": true, "ETHUSDT": true})
	expect(`{"id":2,"method":"UNSUBSCRIBE","params":["btcusdt@aggTrade","ethusdt@aggTrade"]}`)
	sh.add([]string{"SOLUSDT"}) // the shard is idle or about to be: it must reconnect carrying SOL
	expect("solusdt@aggTrade")
}

// add and drop while the shard is still dialing (no live connection to send to): once connected it subscribes what
// was added and unsubscribes what was dropped, so a dropped symbol cannot keep streaming on the new connection.
func TestShardChangesDuringDial(t *testing.T) {
	hold := make(chan struct{})
	_, expect := fakeBinance(t, hold, func(*websocket.Conn, string) bool { return false })
	sh := runShard(t, "BTCUSDT", "ETHUSDT")
	expect("btcusdt@aggTrade/ethusdt@aggTrade") // the handshake is held: the shard is mid-dial
	sh.add([]string{"SOLUSDT"})
	sh.drop(map[string]bool{"ETHUSDT": true})
	close(hold)
	expect(`{"id":1,"method":"SUBSCRIBE","params":["solusdt@aggTrade"]}`)
	expect(`{"id":2,"method":"UNSUBSCRIBE","params":["ethusdt@aggTrade"]}`)
}

// Binance answers a request with {"result":null,"id":n}; any other reply means the change did not take, so handle()
// closes the connection and the reconnect's stream list carries every symbol. (Live, Binance accepts unknown streams
// with result:null and closes on a malformed request itself; this guards any other reply shape.)
func TestHandleReplies(t *testing.T) {
	seen, expect := fakeBinance(t, nil, func(*websocket.Conn, string) bool { return false })
	for _, tc := range []struct {
		reply    string
		rejected bool
	}{
		{`{"result":null,"id":1}`, false},
		{`{"code":2,"msg":"Invalid request: request ID must be an unsigned integer"}`, true},
		{`{"error":{"code":2,"msg":"Invalid request: streams must be an array"},"id":1}`, true},
	} {
		c, _, err := (&websocket.Dialer{EnableCompression: true}).Dial(wsBase+"btcusdt@aggTrade", nil)
		if err != nil {
			t.Fatal(err)
		}
		expect("btcusdt@aggTrade")
		sh := newShard(0, []string{"BTCUSDT"})
		sh.conn = c
		sh.handle([]byte(tc.reply), nil, &Stats{})
		if tc.rejected {
			expect("closed")
			continue
		}
		select {
		case got := <-seen:
			t.Fatalf("%s: connection changed: %s", tc.reply, got)
		case <-time.After(300 * time.Millisecond):
		}
		c.Close()
		expect("closed")
	}
}

// The status file's counts: a shard whose symbols were all dropped is idle, neither expected up nor counted up, so
// its still-open connection cannot make the status say 9/8 (is_healthy() wants up == total).
func TestConnCounts(t *testing.T) {
	a, b, idle := newShard(0, []string{"A"}), newShard(1, []string{"B"}), newShard(2, nil)
	a.connected.Store(true)
	idle.connected.Store(true) // emptied by drop() while its connection is open
	if total, up := connCounts([]*Shard{a, b, idle}); total != 2 || up != 1 {
		t.Fatalf("total %d up %d, want 2 and 1", total, up)
	}
}

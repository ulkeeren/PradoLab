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

// add and drop change a live connection's streams with (UN)SUBSCRIBE instead of reconnecting; a shard whose
// symbols were all dropped idles and connects again when a refresh gives it new ones.
func TestShardLiveSubscribe(t *testing.T) {
	seen := make(chan string, 16) // per connection: its streams, then every message it received
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&websocket.Upgrader{}).Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer c.Close()
		seen <- r.URL.Query().Get("streams")
		for {
			_, msg, err := c.ReadMessage()
			if err != nil {
				return
			}
			seen <- strings.TrimSpace(string(msg)) // WriteJSON ends with a newline
			if strings.Contains(string(msg), "UNSUBSCRIBE") {
				return // drop the connection: the shard reconnects with what it has left
			}
		}
	}))
	defer srv.Close()
	defer func(old string) { wsBase = old }(wsBase)
	wsBase = "ws" + strings.TrimPrefix(srv.URL, "http") + "/stream?streams="

	expect := func(want string) {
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
	ctx, cancel := context.WithCancel(context.Background())
	sh := newShard(0, []string{"BTCUSDT"})
	done := make(chan struct{})
	go func() { sh.run(ctx, make(chan Trade), &Stats{}); close(done) }()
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
	cancel()
	<-done
}

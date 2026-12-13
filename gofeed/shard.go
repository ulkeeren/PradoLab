package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"log"
	"math"
	"net"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gorilla/websocket"
)

var wsBase = "wss://fstream.binance.com/market/stream?streams=" // a var so tests can point it at a fake server

const readTimeout = 70 * time.Second // no frame (data, ping or pong) for this long = dead connection

// pingEvery is how often we ping Binance; --metrics-addr shortens it to measure the round trip (well inside Binance's
// 10 incoming messages per second per connection).
var pingEvery = 30 * time.Second

type Stats struct {
	msgs, badMsgs, reconnects, gaps atomic.Int64
	offsetBits                      atomic.Uint64 // Binance clock minus local clock, ms (float64 bits)
}

func (s *Stats) setOffset(ms float64) { s.offsetBits.Store(math.Float64bits(ms)) }
func (s *Stats) offset() float64      { return math.Float64frombits(s.offsetBits.Load()) }

// Shard is one websocket connection carrying up to --streams-per-conn aggTrade streams.
type Shard struct {
	id        int
	mu        sync.Mutex
	symbols   []string
	conn      *websocket.Conn // the live connection (nil between sessions); data frames are written under mu
	reqID     int
	wake      chan struct{} // add() wakes a shard idling with no symbols
	connected atomic.Bool
	msgs      atomic.Int64
	lagMu     sync.Mutex
	lag       []float64        // local receive time - exchange event time, ms
	lastAgg   map[string]int64 // only touched by the shard's own goroutine

	// for /metrics (metrics.go)
	bytes, gaps, reconnects atomic.Int64
	mlag                    []float64    // like lag, drained by the metrics window; filled only while metricsOn
	pingNs                  atomic.Int64 // last ping -> pong round trip, ns; 0 = none yet
	tcp                     net.Conn     // the live TCP connection under the TLS, for its TCP stats; under mu
}

func newShard(id int, symbols []string) *Shard {
	return &Shard{id: id, symbols: symbols, wake: make(chan struct{}, 1), lastAgg: map[string]int64{}}
}

func (s *Shard) list() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.symbols)
}

func (s *Shard) drainLag() []float64 {
	s.lagMu.Lock()
	defer s.lagMu.Unlock()
	l := s.lag
	s.lag = nil
	return l
}

// connCounts is what the status file reports: connections that should be up, and those that are. A shard whose
// symbols were all dropped is idle, not down, even while its emptied connection is still open.
func connCounts(shards []*Shard) (total, up int) {
	for _, sh := range shards {
		if len(sh.list()) > 0 {
			total++
			if sh.connected.Load() {
				up++
			}
		}
	}
	return total, up
}

func streams(syms []string) []string {
	out := make([]string, len(syms))
	for i, sym := range syms {
		out[i] = strings.ToLower(sym) + "@aggTrade"
	}
	return out
}

// spread places syms on the shards so that every connection carries about the same load: heaviest first, each
// symbol goes to the shard with the smallest summed weight that still has room (greedy LPT). Live shards keep
// their symbols and subscribe to their new ones at once; the returned groups need new shards (with no shards yet,
// one per perConn symbols). The old contiguous slices of the volume ranking put the most liquid 200 symbols on one
// connection, the one that fell behind and got dropped in bursts.
func spread(shards []*Shard, syms []string, weight func(string) float64, perConn int) [][]string {
	n := len(shards)
	if n == 0 {
		n = (len(syms) + perConn - 1) / perConn
	}
	load, size, groups := make([]float64, n), make([]int, n), make([][]string, n)
	for i, sh := range shards {
		for _, sym := range sh.list() {
			load[i] += weight(sym)
			size[i]++
		}
	}
	syms = slices.Clone(syms)
	slices.SortStableFunc(syms, func(a, b string) int { return cmp.Compare(weight(b), weight(a)) })
	for _, sym := range syms {
		best := -1
		for i := range load {
			if size[i] < perConn && (best < 0 || load[i] < load[best]) {
				best = i
			}
		}
		if best < 0 { // every connection is full
			best = len(load)
			load, size, groups = append(load, 0), append(size, 0), append(groups, nil)
		}
		groups[best] = append(groups[best], sym)
		load[best] += weight(sym)
		size[best]++
	}
	var fresh [][]string
	for i, g := range groups {
		if len(g) > 0 && i < len(shards) {
			shards[i].add(g)
		} else if len(g) > 0 {
			fresh = append(fresh, g)
		}
	}
	return fresh
}

// add subscribes the live connection to syms without reconnecting, so the shard's other symbols lose nothing.
func (s *Shard) add(syms []string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.symbols = append(s.symbols, syms...)
	s.send("SUBSCRIBE", syms)
	select {
	case s.wake <- struct{}{}:
	default:
	}
}

// drop unsubscribes these on the live connection; the next (re)connect leaves them out anyway.
func (s *Shard) drop(gone map[string]bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var kept, removed []string
	for _, sym := range s.symbols {
		if gone[sym] {
			removed = append(removed, sym)
		} else {
			kept = append(kept, sym)
		}
	}
	s.symbols = kept
	s.send("UNSUBSCRIBE", removed)
}

// send changes the live connection's streams; the caller holds s.mu. Between sessions it does nothing: the next
// connection is dialed with the current list. A failed write closes the connection so the reconnect carries it instead.
func (s *Shard) send(method string, syms []string) {
	if s.conn == nil || len(syms) == 0 {
		return
	}
	s.reqID++
	s.conn.SetWriteDeadline(time.Now().Add(5 * time.Second))
	if err := s.conn.WriteJSON(map[string]any{"method": method, "params": streams(syms), "id": s.reqID}); err != nil {
		log.Printf("shard %d %s %v: %v; reconnecting", s.id, method, head(syms), err)
		s.conn.Close()
	}
}

func (s *Shard) run(ctx context.Context, out chan<- Trade, st *Stats) {
	backoff := time.Second
	for {
		syms := s.list()
		if len(syms) == 0 { // every symbol was dropped: idle until a refresh adds some
			log.Printf("shard %d has no symbols, idle", s.id)
			select {
			case <-ctx.Done():
				return
			case <-s.wake:
				continue
			}
		}
		up, err := s.session(ctx, syms, out, st)
		s.connected.Store(false)
		if ctx.Err() != nil {
			return
		}
		if up {
			backoff = time.Second
		}
		log.Printf("shard %d dropped: %v; reconnecting in %v", s.id, err, backoff)
		st.reconnects.Add(1)
		s.reconnects.Add(1)
		select {
		case <-ctx.Done():
			return
		case <-time.After(backoff):
		}
		backoff = min(backoff*2, 30*time.Second)
	}
}

// session runs one connection until it fails or ctx is cancelled. up reports whether it ever connected.
func (s *Shard) session(ctx context.Context, syms []string, out chan<- Trade, st *Stats) (up bool, err error) {
	// Compression (permessage-deflate) cuts the bytes per message ~1.5x. Without it, in the 23.11.2026 burst the
	// home line could not carry both recorders and Binance kept dropping this one while Python (compressed) held on.
	d := websocket.Dialer{HandshakeTimeout: 15 * time.Second, Proxy: http.ProxyFromEnvironment, ReadBufferSize: 64 << 10,
		EnableCompression: true, NetDialContext: s.dial}
	c, resp, err := d.DialContext(ctx, wsBase+strings.Join(streams(syms), "/"), nil)
	if err != nil {
		return false, err
	}
	defer c.Close()
	defer func() { s.mu.Lock(); s.tcp = nil; s.mu.Unlock() }()
	s.mu.Lock()
	s.conn = c
	var missed, stale []string // added or dropped while we were dialing
	for _, sym := range s.symbols {
		if !slices.Contains(syms, sym) {
			missed = append(missed, sym)
		}
	}
	for _, sym := range syms {
		if !slices.Contains(s.symbols, sym) {
			stale = append(stale, sym)
		}
	}
	s.send("SUBSCRIBE", missed)
	s.send("UNSUBSCRIBE", stale)
	s.mu.Unlock()
	defer func() { s.mu.Lock(); s.conn = nil; s.mu.Unlock() }()
	defer context.AfterFunc(ctx, func() { c.Close() })() // unblocks the read on shutdown
	done := make(chan struct{})
	defer close(done)

	alive := func() { c.SetReadDeadline(time.Now().Add(readTimeout)) }
	alive()
	c.SetPongHandler(func(data string) error { // our ping carries its send time; the pong echoes it
		alive()
		if len(data) == 8 {
			s.pingNs.Store(max(1, time.Now().UnixNano()-int64(binary.BigEndian.Uint64([]byte(data)))))
		}
		return nil
	})
	c.SetPingHandler(func(data string) error { // Binance pings us; answering keeps the connection, like the default handler
		alive()
		err := c.WriteControl(websocket.PongMessage, []byte(data), time.Now().Add(5*time.Second))
		var ne net.Error
		if errors.Is(err, websocket.ErrCloseSent) || errors.As(err, &ne) {
			return nil
		}
		return err
	})
	go func() { // our own pings detect a silently dead TCP connection
		t := time.NewTicker(pingEvery)
		defer t.Stop()
		for {
			select {
			case <-done:
				return
			case <-t.C:
				c.WriteControl(websocket.PingMessage, binary.BigEndian.AppendUint64(nil, uint64(time.Now().UnixNano())),
					time.Now().Add(5*time.Second))
			}
		}
	}()

	s.connected.Store(true)
	log.Printf("shard %d connected (%d streams, compression %q)", s.id, len(syms), resp.Header.Get("Sec-WebSocket-Extensions"))
	for {
		_, msg, err := c.ReadMessage()
		if err != nil {
			return true, err
		}
		alive()
		s.handle(msg, out, st)
	}
}

type aggTradeMsg struct {
	Data *struct {
		Event     string `json:"e"`
		EventTime int64  `json:"E"`
		Symbol    string `json:"s"`
		AggID     int64  `json:"a"`
		Price     string `json:"p"`
		Qty       string `json:"q"`
		FirstID   int64  `json:"f"`
		LastID    int64  `json:"l"`
		TradeTime int64  `json:"T"`
		IsSell    bool   `json:"m"` // buyer is maker = the aggressor sold
	} `json:"data"`
}

func (s *Shard) handle(raw []byte, out chan<- Trade, st *Stats) {
	recvMs := float64(time.Now().UnixMicro()) / 1000
	var m aggTradeMsg
	if err := json.Unmarshal(raw, &m); err != nil {
		st.badMsgs.Add(1)
		return
	}
	d := m.Data
	if d == nil { // a (UN)SUBSCRIBE answer: {"result":null,"id":1}, anything else means the change did not take
		if !bytes.Contains(raw, []byte(`"result":null`)) {
			log.Printf("shard %d: request rejected: %s; reconnecting with the full list", s.id, raw)
			s.mu.Lock()
			if s.conn != nil {
				s.conn.Close()
			}
			s.mu.Unlock()
		}
		return
	}
	if d.Event != "aggTrade" {
		return
	}
	price, err1 := strconv.ParseFloat(d.Price, 64)
	qty, err2 := strconv.ParseFloat(d.Qty, 64)
	if err1 != nil || err2 != nil || d.Symbol == "" || len(d.Symbol) > 24 || d.TradeTime == 0 {
		st.badMsgs.Add(1)
		return
	}
	st.msgs.Add(1)
	s.msgs.Add(1)
	lag := recvMs + st.offset() - float64(d.EventTime)
	s.lagMu.Lock()
	s.lag = append(s.lag, lag)
	if metricsOn.Load() {
		s.mlag = append(s.mlag, lag)
	}
	s.lagMu.Unlock()

	// aggTrade ids are sequential per symbol: a hole means trades we never received
	if prev, ok := s.lastAgg[d.Symbol]; ok && d.AggID != prev+1 {
		st.gaps.Add(1)
		s.gaps.Add(1)
		log.Printf("%s: agg id gap %d -> %d", d.Symbol, prev, d.AggID)
	}
	s.lastAgg[d.Symbol] = d.AggID

	out <- Trade{d.Symbol, d.AggID, price, qty, d.FirstID, d.LastID, d.TradeTime, d.IsSell}
}

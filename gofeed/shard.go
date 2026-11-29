package main

import (
	"context"
	"encoding/json"
	"errors"
	"log"
	"math"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gorilla/websocket"
)

const (
	wsBase      = "wss://fstream.binance.com/market/stream?streams="
	pingEvery   = 30 * time.Second
	readTimeout = 70 * time.Second // no frame (data, ping or pong) for this long = dead connection
)

type Stats struct {
	msgs, badMsgs, reconnects, gaps atomic.Int64
	offsetBits                      atomic.Uint64 // Binance clock minus local clock, ms (float64 bits)
	mu                              sync.Mutex
	lag                             []float64 // local receive time - exchange event time, ms
}

func (s *Stats) setOffset(ms float64) { s.offsetBits.Store(math.Float64bits(ms)) }
func (s *Stats) offset() float64      { return math.Float64frombits(s.offsetBits.Load()) }

func (s *Stats) drainLag() []float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	l := s.lag
	s.lag = nil
	return l
}

// Shard is one websocket connection carrying up to --streams-per-conn aggTrade streams.
type Shard struct {
	id        int
	mu        sync.Mutex
	symbols   []string
	connected atomic.Bool
	lastAgg   map[string]int64 // only touched by the shard's own goroutine
}

func newShard(id int, symbols []string) *Shard {
	return &Shard{id: id, symbols: symbols, lastAgg: map[string]int64{}}
}

func (s *Shard) url() (string, int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	parts := make([]string, len(s.symbols))
	for i, sym := range s.symbols {
		parts[i] = strings.ToLower(sym) + "@aggTrade"
	}
	return wsBase + strings.Join(parts, "/"), len(parts)
}

// drop stops subscribing to these on the next (re)connect; the live connection keeps carrying them until then.
func (s *Shard) drop(gone map[string]bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	kept := s.symbols[:0:0]
	for _, sym := range s.symbols {
		if !gone[sym] {
			kept = append(kept, sym)
		}
	}
	s.symbols = kept
}

func (s *Shard) run(ctx context.Context, out chan<- Trade, st *Stats) {
	backoff := time.Second
	for {
		url, n := s.url()
		if n == 0 {
			log.Printf("shard %d has no symbols left, exiting", s.id)
			return
		}
		up, err := s.session(ctx, url, n, out, st)
		s.connected.Store(false)
		if ctx.Err() != nil {
			return
		}
		if up {
			backoff = time.Second
		}
		log.Printf("shard %d dropped: %v; reconnecting in %v", s.id, err, backoff)
		st.reconnects.Add(1)
		select {
		case <-ctx.Done():
			return
		case <-time.After(backoff):
		}
		backoff = min(backoff*2, 30*time.Second)
	}
}

// session runs one connection until it fails or ctx is cancelled. up reports whether it ever connected.
func (s *Shard) session(ctx context.Context, url string, n int, out chan<- Trade, st *Stats) (up bool, err error) {
	// Compression (permessage-deflate) cuts the bytes per message ~1.5x. Without it, in the 23.11.2026 burst the
	// home line could not carry both recorders and Binance kept dropping this one while Python (compressed) held on.
	d := websocket.Dialer{HandshakeTimeout: 15 * time.Second, Proxy: http.ProxyFromEnvironment, ReadBufferSize: 64 << 10,
		EnableCompression: true}
	c, resp, err := d.DialContext(ctx, url, nil)
	if err != nil {
		return false, err
	}
	defer c.Close()
	defer context.AfterFunc(ctx, func() { c.Close() })() // unblocks the read on shutdown
	done := make(chan struct{})
	defer close(done)

	alive := func() { c.SetReadDeadline(time.Now().Add(readTimeout)) }
	alive()
	c.SetPongHandler(func(string) error { alive(); return nil })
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
				c.WriteControl(websocket.PingMessage, nil, time.Now().Add(5*time.Second))
			}
		}
	}()

	s.connected.Store(true)
	log.Printf("shard %d connected (%d streams, compression %q)", s.id, n, resp.Header.Get("Sec-WebSocket-Extensions"))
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
	if d == nil || d.Event != "aggTrade" {
		return
	}
	price, err1 := strconv.ParseFloat(d.Price, 64)
	qty, err2 := strconv.ParseFloat(d.Qty, 64)
	if err1 != nil || err2 != nil || d.Symbol == "" || len(d.Symbol) > 24 || d.TradeTime == 0 {
		st.badMsgs.Add(1)
		return
	}
	st.msgs.Add(1)
	st.mu.Lock()
	st.lag = append(st.lag, recvMs+st.offset()-float64(d.EventTime))
	st.mu.Unlock()

	// aggTrade ids are sequential per symbol: a hole means trades we never received
	if prev, ok := s.lastAgg[d.Symbol]; ok && d.AggID != prev+1 {
		st.gaps.Add(1)
		log.Printf("%s: agg id gap %d -> %d", d.Symbol, prev, d.AggID)
	}
	s.lastAgg[d.Symbol] = d.AggID

	out <- Trade{d.Symbol, d.AggID, price, qty, d.FirstID, d.LastID, d.TradeTime, d.IsSell}
}

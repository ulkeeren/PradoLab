// goeng is the Go engine of the TG-42 language comparison. Its hot path is the same in all three engines:
// read a bookTicker, parse bid/ask into fixed point, strategy (buy at the ask when the mid rises, sell at the bid
// when it falls), risk check (worst-case position and notional), build and HMAC-SHA256 sign a Binance WS API
// order.place, send it. Acks are read on a second goroutine and release the order's reserved position.
//
//	goeng -md ws://127.0.0.1:9100/stream -api ws://127.0.0.1:9100/ws-api
package main

import (
	"bytes"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"flag"
	"fmt"
	"hash"
	"io"
	"log"
	"slices"
	"strconv"
	"sync/atomic"
	"time"

	"github.com/gorilla/websocket"
	"pradolab/engine/clock"
)

const (
	apiKey, secret = "benchkey", "benchsecret" // the mock's test credentials
	scale          = 100_000_000               // prices and quantities are int64 in 1e-8 units
	qty            = 100_000                   // 0.001 BTC per order
	maxPos         = 5 * qty                   // worst-case |position| including orders in flight
	maxNotional    = 1_000 * scale             // USDT per order
)

type engine struct {
	api      *websocket.Conn
	mac      hash.Hash
	prevMid  int64
	reserved atomic.Int64 // position if every order in flight filled
	nextID   int64
	order    []byte // reused buffers: the hot path allocates nothing
	query    []byte
	sig      [64]byte
	lat      []int64 // ns
}

func main() {
	md := flag.String("md", "ws://127.0.0.1:9100/stream", "market data websocket")
	apiURL := flag.String("api", "ws://127.0.0.1:9100/ws-api", "order websocket")
	flag.Parse()

	mc := dial(*md)
	e := &engine{api: dial(*apiURL), mac: hmac.New(sha256.New, []byte(secret)),
		order: make([]byte, 0, 512), query: make([]byte, 0, 256), lat: make([]int64, 0, 1<<20)}
	go e.acks()

	buf := make([]byte, 4096)
	for {
		_, r, err := mc.NextReader()
		if err != nil {
			break // the mock closes the stream when it is done
		}
		n, err := readAll(r, buf)
		if err != nil {
			log.Fatal(err)
		}
		t0 := clock.Now()
		if e.onTick(buf[:n]) {
			e.lat = append(e.lat, clock.Now()-t0)
		}
	}
	report(e.lat)
}

// onTick runs the strategy on one bookTicker and sends at most one order; true when it sent one.
func (e *engine) onTick(msg []byte) bool {
	bid, ok1 := field(msg, `"b":"`)
	ask, ok2 := field(msg, `"a":"`)
	if !ok1 || !ok2 {
		return false
	}
	mid := bid + ask // twice the mid; only its direction matters
	prev := e.prevMid
	e.prevMid = mid
	if prev == 0 || mid == prev {
		return false
	}
	side, px, signed := "BUY", ask, int64(qty)
	if mid < prev {
		side, px, signed = "SELL", bid, -qty
	}
	if r := e.reserved.Load() + signed; r > maxPos || r < -maxPos || px*qty/scale > maxNotional {
		return false // risk: would breach the position or notional limit
	}
	e.reserved.Add(signed)
	e.send(side, px)
	return true
}

func (e *engine) send(side string, px int64) {
	e.nextID++
	ts := time.Now().UnixMilli()
	// signature payload: every param but the signature, sorted by key, as a query string
	q := e.query[:0]
	q = append(q, "apiKey="+apiKey+"&newClientOrderId="...)
	q = append(q, side[0]) // B or S: the ack names the clientOrderId, so it tells which reservation to release
	q = strconv.AppendInt(q, e.nextID, 10)
	q = append(q, "&price="...)
	q = appendFixed(q, px)
	q = append(q, "&quantity="...)
	q = appendFixed(q, qty)
	q = append(q, "&side="...)
	q = append(q, side...)
	q = append(q, "&symbol=BTCUSDT&timeInForce=IOC&timestamp="...)
	q = strconv.AppendInt(q, ts, 10)
	q = append(q, "&type=LIMIT"...)
	e.query = q
	e.mac.Reset()
	e.mac.Write(q)
	var sum [32]byte
	hex.Encode(e.sig[:], e.mac.Sum(sum[:0]))

	o := e.order[:0]
	o = append(o, `{"id":"`...)
	o = strconv.AppendInt(o, e.nextID, 10)
	o = append(o, `","method":"order.place","params":{"apiKey":"`+apiKey+`","newClientOrderId":"`...)
	o = append(o, side[0])
	o = strconv.AppendInt(o, e.nextID, 10)
	o = append(o, `","price":"`...)
	o = appendFixed(o, px)
	o = append(o, `","quantity":"`...)
	o = appendFixed(o, qty)
	o = append(o, `","side":"`...)
	o = append(o, side...)
	o = append(o, `","symbol":"BTCUSDT","timeInForce":"IOC","timestamp":`...)
	o = strconv.AppendInt(o, ts, 10)
	o = append(o, `,"type":"LIMIT","signature":"`...)
	o = append(o, e.sig[:]...)
	o = append(o, `"}}`...)
	e.order = o
	if err := e.api.WriteMessage(websocket.TextMessage, o); err != nil {
		log.Fatal(err)
	}
}

// acks reads order answers; an IOC that expired unfilled gives its reserved position back.
func (e *engine) acks() {
	for {
		_, msg, err := e.api.ReadMessage()
		if err != nil {
			return
		}
		if bytes.Contains(msg, []byte(`"status":"EXPIRED"`)) { // an unfilled IOC gives its reservation back
			if bytes.Contains(msg, []byte(`"clientOrderId":"B`)) {
				e.reserved.Add(-qty)
			} else if bytes.Contains(msg, []byte(`"clientOrderId":"S`)) {
				e.reserved.Add(qty)
			}
		}
	}
}

// field parses the decimal string after key (e.g. `"b":"97000.10"`) into 1e-8 units.
func field(msg []byte, key string) (int64, bool) {
	i := bytes.Index(msg, []byte(key))
	if i < 0 {
		return 0, false
	}
	var v, frac int64
	dot := -1
	for j := i + len(key); j < len(msg); j++ {
		c := msg[j]
		switch {
		case c >= '0' && c <= '9':
			v = v*10 + int64(c-'0')
			if dot >= 0 {
				frac++
			}
		case c == '.':
			dot = j
		case c == '"':
			for ; frac < 8; frac++ {
				v *= 10
			}
			return v, true
		default:
			return 0, false
		}
	}
	return 0, false
}

// appendFixed writes 1e-8 units as a decimal with the trailing zeros cut ("97000.1", "0.001").
func appendFixed(b []byte, v int64) []byte {
	b = strconv.AppendInt(b, v/scale, 10)
	f := v % scale
	if f == 0 {
		return b
	}
	var d [8]byte
	for k := 7; k >= 0; k-- {
		d[k] = byte('0' + f%10)
		f /= 10
	}
	end := 8
	for d[end-1] == '0' {
		end--
	}
	return append(append(b, '.'), d[:end]...)
}

func readAll(r io.Reader, buf []byte) (int, error) {
	n := 0
	for {
		k, err := r.Read(buf[n:])
		n += k
		if err == io.EOF {
			return n, nil
		}
		if err != nil {
			return n, err
		}
		if n == len(buf) {
			return n, fmt.Errorf("message longer than %d bytes", len(buf))
		}
	}
}

func dial(url string) *websocket.Conn {
	c, _, err := websocket.DefaultDialer.Dial(url, nil)
	if err != nil {
		log.Fatal(err)
	}
	if t, ok := c.NetConn().(interface{ SetNoDelay(bool) error }); ok {
		t.SetNoDelay(true)
	}
	return c
}

// report prints the engine's own tick-in to order-out time (parse, strategy, risk, sign, write).
func report(lat []int64) {
	if len(lat) == 0 {
		fmt.Println(`{"internal":true,"n":0}`)
		return
	}
	slices.Sort(lat)
	q := func(p float64) float64 { return float64(lat[int(p*float64(len(lat)-1))]) / 1e3 }
	fmt.Printf(`{"internal":true,"n":%d,"p50_us":%.2f,"p99_us":%.2f,"p999_us":%.2f,"max_us":%.2f}`+"\n",
		len(lat), q(.5), q(.99), q(.999), q(1))
}

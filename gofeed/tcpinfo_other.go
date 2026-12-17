//go:build !windows

package main

import "net"

// TCP stats are read through Windows' SIO_TCP_INFO only.
func tcpInfo(net.Conn) (tcpStats, bool) { return tcpStats{}, false }

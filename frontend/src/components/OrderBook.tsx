import React, { useEffect, useRef, useState, useCallback } from 'react'
import { Box, Typography, Divider, CircularProgress } from '@mui/material'
import axios from 'axios'

interface OrderBookProps {
  symbol?: string
}

interface Level {
  price: number
  qty:   number
  total: number   // cumulative
}

interface BookState {
  bids:   Level[]
  asks:   Level[]
  spread: number
  midPrice: number
}

const DEPTH = 16   // rows to show per side

function buildLevels(raw: number[][], maxTotal: number): Level[] {
  let cum = 0
  return raw.map(([price, qty]) => {
    cum += qty
    return { price, qty, total: cum }
  })
}

function pct(value: number, max: number) {
  return Math.min((value / max) * 100, 100)
}

function fp(n: number, decimals = 2) {
  return n.toLocaleString('en-US', { minimumFractionDigits: decimals, maximumFractionDigits: decimals })
}

const OrderBook: React.FC<OrderBookProps> = ({ symbol = 'BTC/USDT' }) => {
  const [book,    setBook]    = useState<BookState | null>(null)
  const [loading, setLoading] = useState(true)
  const wsRef = useRef<WebSocket | null>(null)
  const binSym = symbol.replace('/', '').toLowerCase()   // btcusdt

  // ── Snapshot from backend ─────────────────────────────────────────────────
  const loadSnapshot = useCallback(async () => {
    try {
      const res = await axios.get(`/api/v1/prices/orderbook/${binSym.toUpperCase()}?limit=${DEPTH * 2}`)
      const d   = res.data?.data
      if (!d) return
      applySnapshot(d.bids, d.asks)
    } catch (_) {}
    finally { setLoading(false) }
  }, [binSym])

  function applySnapshot(rawBids: number[][], rawAsks: number[][]) {
    const bidsSlice = rawBids.slice(0, DEPTH)
    const asksSlice = rawAsks.slice(0, DEPTH)

    // Cumulative totals
    let bCum = 0, aCum = 0
    const bids: Level[] = bidsSlice.map(([price, qty]) => { bCum += qty; return { price, qty, total: bCum } })
    const asks: Level[]  = asksSlice.map(([price, qty]) => { aCum += qty; return { price, qty, total: aCum } })

    const maxTotal = Math.max(bids[bids.length-1]?.total ?? 1, asks[asks.length-1]?.total ?? 1)

    const bestBid = bids[0]?.price ?? 0
    const bestAsk = asks[0]?.price ?? 0
    const spread  = bestAsk - bestBid
    const midPrice = (bestBid + bestAsk) / 2

    setBook({
      bids: bids.map(l => ({ ...l, total: l.total })),
      asks: asks.map(l => ({ ...l, total: l.total })),
      spread, midPrice,
    })
  }

  // ── Binance depth WebSocket ───────────────────────────────────────────────
  const connectWS = useCallback(() => {
    if (wsRef.current) { wsRef.current.close(); wsRef.current = null }

    const ws = new WebSocket(`wss://stream.binance.com:9443/ws/${binSym}@depth20@100ms`)

    ws.onmessage = (event) => {
      try {
        const d = JSON.parse(event.data)
        // depth20 stream: { bids: [[price, qty], ...], asks: [...] }
        if (d.bids && d.asks) {
          applySnapshot(
            d.bids.map((b: string[]) => [parseFloat(b[0]), parseFloat(b[1])]),
            d.asks.map((a: string[]) => [parseFloat(a[0]), parseFloat(a[1])]),
          )
        }
      } catch (_) {}
    }

    ws.onclose = () => {
      // Reconnect after 3s
      setTimeout(() => { if (wsRef.current === ws) connectWS() }, 3000)
    }

    wsRef.current = ws
  }, [binSym])

  useEffect(() => {
    setLoading(true)
    loadSnapshot()
    connectWS()
    return () => { wsRef.current?.close(); wsRef.current = null }
  }, [loadSnapshot, connectWS])

  // ── Render ────────────────────────────────────────────────────────────────
  if (loading && !book) {
    return (
      <Box sx={{ display:'flex', alignItems:'center', justifyContent:'center', height:'100%' }}>
        <CircularProgress size={22} sx={{ color:'#00d4ff' }} />
      </Box>
    )
  }

  if (!book) return null

  const maxTotal = Math.max(
    book.bids[book.bids.length-1]?.total ?? 1,
    book.asks[book.asks.length-1]?.total ?? 1,
  )

  const priceDecimals = book.midPrice > 1000 ? 2 : book.midPrice > 1 ? 4 : 6
  const qtyDecimals   = book.midPrice > 10000 ? 5 : 4

  return (
    <Box sx={{ height:'100%', display:'flex', flexDirection:'column', background:'#0a0f1a', fontSize:'11px' }}>

      {/* Column headers */}
      <Box sx={{ display:'grid', gridTemplateColumns:'1fr 1fr 1fr', px:1.5, py:0.5, borderBottom:'1px solid #0f1c2e', flexShrink:0 }}>
        {['Price', 'Amount', 'Total'].map(h => (
          <Typography key={h} sx={{ color:'#334455', fontSize:'9px', letterSpacing:0.8, textAlign: h==='Price'?'left':'right' }}>
            {h}
          </Typography>
        ))}
      </Box>

      {/* ASKS (sell orders) — reversed so best ask is at bottom near mid price */}
      <Box sx={{ flex:1, overflow:'hidden', display:'flex', flexDirection:'column-reverse' }}>
        {book.asks.map((level, i) => (
          <Box key={i} sx={{ position:'relative', display:'grid', gridTemplateColumns:'1fr 1fr 1fr',
            px:1.5, py:'1px', '&:hover':{ background:'rgba(255,255,255,0.03)' } }}>
            {/* depth bar */}
            <Box sx={{
              position:'absolute', right:0, top:0, bottom:0,
              width:`${pct(level.total, maxTotal)}%`,
              background:'rgba(239,83,80,0.12)',
              pointerEvents:'none',
            }} />
            <Typography sx={{ color:'#ef5350', fontSize:'11px', fontFamily:'monospace', position:'relative', zIndex:1 }}>
              {fp(level.price, priceDecimals)}
            </Typography>
            <Typography sx={{ color:'#8899aa', fontSize:'11px', fontFamily:'monospace', textAlign:'right', position:'relative', zIndex:1 }}>
              {fp(level.qty, qtyDecimals)}
            </Typography>
            <Typography sx={{ color:'#556677', fontSize:'10px', fontFamily:'monospace', textAlign:'right', position:'relative', zIndex:1 }}>
              {fp(level.total, qtyDecimals)}
            </Typography>
          </Box>
        ))}
      </Box>

      {/* Mid price + spread */}
      <Box sx={{ px:1.5, py:0.6, borderTop:'1px solid #0f1c2e', borderBottom:'1px solid #0f1c2e',
        display:'flex', alignItems:'center', justifyContent:'space-between', flexShrink:0,
        background:'#0d1628' }}>
        <Typography sx={{ color:'#e8eef4', fontSize:'13px', fontWeight:700, fontFamily:'monospace' }}>
          {fp(book.midPrice, priceDecimals)}
        </Typography>
        <Box sx={{ display:'flex', gap:1, alignItems:'center' }}>
          <Typography sx={{ color:'#334455', fontSize:'9px' }}>Spread</Typography>
          <Typography sx={{ color:'#556677', fontSize:'10px', fontFamily:'monospace' }}>
            {fp(book.spread, priceDecimals)}
          </Typography>
          <Typography sx={{ color:'#334455', fontSize:'9px' }}>
            ({((book.spread / book.midPrice) * 100).toFixed(4)}%)
          </Typography>
        </Box>
      </Box>

      {/* BIDS (buy orders) */}
      <Box sx={{ flex:1, overflow:'hidden', display:'flex', flexDirection:'column' }}>
        {book.bids.map((level, i) => (
          <Box key={i} sx={{ position:'relative', display:'grid', gridTemplateColumns:'1fr 1fr 1fr',
            px:1.5, py:'1px', '&:hover':{ background:'rgba(255,255,255,0.03)' } }}>
            {/* depth bar */}
            <Box sx={{
              position:'absolute', right:0, top:0, bottom:0,
              width:`${pct(level.total, maxTotal)}%`,
              background:'rgba(38,166,154,0.12)',
              pointerEvents:'none',
            }} />
            <Typography sx={{ color:'#26a69a', fontSize:'11px', fontFamily:'monospace', position:'relative', zIndex:1 }}>
              {fp(level.price, priceDecimals)}
            </Typography>
            <Typography sx={{ color:'#8899aa', fontSize:'11px', fontFamily:'monospace', textAlign:'right', position:'relative', zIndex:1 }}>
              {fp(level.qty, qtyDecimals)}
            </Typography>
            <Typography sx={{ color:'#556677', fontSize:'10px', fontFamily:'monospace', textAlign:'right', position:'relative', zIndex:1 }}>
              {fp(level.total, qtyDecimals)}
            </Typography>
          </Box>
        ))}
      </Box>

      {/* Footer: bid/ask pressure bar */}
      <Box sx={{ px:1.5, py:0.5, borderTop:'1px solid #0f1c2e', flexShrink:0 }}>
        {(() => {
          const totalBid = book.bids[book.bids.length-1]?.total ?? 0
          const totalAsk = book.asks[book.asks.length-1]?.total ?? 0
          const total    = totalBid + totalAsk
          const bidPct   = total > 0 ? (totalBid / total) * 100 : 50
          return (
            <Box>
              <Box sx={{ display:'flex', justifyContent:'space-between', mb:0.3 }}>
                <Typography sx={{ color:'#26a69a', fontSize:'9px' }}>
                  B {bidPct.toFixed(1)}%
                </Typography>
                <Typography sx={{ color:'#ef5350', fontSize:'9px' }}>
                  {(100 - bidPct).toFixed(1)}% A
                </Typography>
              </Box>
              <Box sx={{ height:3, borderRadius:1.5, background:'#0f1c2e', overflow:'hidden' }}>
                <Box sx={{ height:'100%', width:`${bidPct}%`, background:'linear-gradient(90deg, #26a69a, #00e676)', transition:'width 0.3s' }} />
              </Box>
            </Box>
          )
        })()}
      </Box>
    </Box>
  )
}

export default OrderBook

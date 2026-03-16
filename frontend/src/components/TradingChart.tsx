import React, {
  useEffect, useLayoutEffect, useRef, useState, useCallback,
} from 'react'
import {
  Box, Typography, CircularProgress, Chip, IconButton, Tooltip,
} from '@mui/material'
import RefreshIcon from '@mui/icons-material/Refresh'
import {
  createChart, ColorType, LineStyle,
  IChartApi, ISeriesApi,
  CandlestickData, SeriesMarker, Time,
} from 'lightweight-charts'
import axios from 'axios'

// ─── Types ────────────────────────────────────────────────────────────────────
interface TradingChartProps { symbol?: string; timeframe?: string; fullscreen?: boolean }

interface KlineBar {
  timestamp: string
  open: number; high: number; low: number; close: number; volume: number
}

interface OrderBlock {
  type: 'bullish' | 'bearish'
  high: number; low: number; open_time: string; strength: number; tested: boolean
}

interface SignalLevel {
  type: 'long' | 'short'
  entry: number; sl: number; tp1: number; tp2: number
  obHigh: number; obLow: number
  time: Time; strength: number; rr: number
}

interface AmdZone {
  phase:      'accumulation' | 'manipulation' | 'distribution'
  start_time: string; end_time: string
  zone_high:  number; zone_low: number; price: number
}

// ─── Constants ────────────────────────────────────────────────────────────────
const TF_MAP: Record<string, string> = {
  '1m':'1m','5m':'5m','15m':'15m','30m':'30m','1h':'1h','4h':'4h','1d':'1d',
}

// Binance WS interval strings
const TF_WS: Record<string, string> = {
  '1m':'1m','5m':'5m','15m':'15m','30m':'30m','1h':'1h','4h':'4h','1d':'1d',
}

const PHASE_COLORS = {
  accumulation: { fill:'rgba(0,229,255,0.10)',  border:'rgba(0,229,255,0.65)', label:'A', text:'#00e5ff' },
  manipulation: { fill:'rgba(255,152,0,0.10)',  border:'rgba(255,152,0,0.75)', label:'M', text:'#ff9800' },
  distribution: { fill:'rgba(239,83,80,0.10)',  border:'rgba(239,83,80,0.75)', label:'D', text:'#ef5350' },
}

// ─── Helpers ─────────────────────────────────────────────────────────────────
function calcATR(bars: KlineBar[], n = 14): number {
  const s = bars.slice(-Math.min(n + 1, bars.length))
  const trs = s.map((b, i) => {
    if (i === 0) return b.high - b.low
    const pc = s[i - 1].close
    return Math.max(b.high - b.low, Math.abs(b.high - pc), Math.abs(b.low - pc))
  })
  return trs.reduce((a, v) => a + v, 0) / (trs.length || 1)
}

function buildSignal(ob: OrderBlock, cp: number, atr: number, opp: OrderBlock[]): Omit<SignalLevel,'time'> | null {
  if (ob.type === 'bearish') {
    if (cp > ob.high * 1.02) return null
    const entry = (ob.high + ob.low) / 2
    const sl = ob.high + atr * 0.8; const d = sl - entry; if (d <= 0) return null
    const near = opp.filter(o => (o.high+o.low)/2 < entry).sort((a,b) => (b.high+b.low)/2-(a.high+a.low)/2)[0]
    const tp1 = near ? (near.high+near.low)/2 : entry - d*1.5
    const tp2 = entry - d*3
    return { type:'short', entry, sl, tp1, tp2, obHigh:ob.high, obLow:ob.low, strength:ob.strength, rr: Math.abs(tp1-entry)/d }
  } else {
    if (cp < ob.low * 0.98) return null
    const entry = (ob.high + ob.low) / 2
    const sl = ob.low - atr * 0.8; const d = entry - sl; if (d <= 0) return null
    const near = opp.filter(o => (o.high+o.low)/2 > entry).sort((a,b) => (a.high+a.low)/2-(b.high+b.low)/2)[0]
    const tp1 = near ? (near.high+near.low)/2 : entry + d*1.5
    const tp2 = entry + d*3
    return { type:'long', entry, sl, tp1, tp2, obHigh:ob.high, obLow:ob.low, strength:ob.strength, rr: Math.abs(tp1-entry)/d }
  }
}

function snapTime(ts: number, times: number[]): number {
  let best = times[0], diff = Math.abs(ts - best)
  times.forEach(t => { const d = Math.abs(ts - t); if (d < diff) { diff = d; best = t } })
  return best
}

function fp(n: number) {
  if (n >= 1000) return '$' + n.toLocaleString('en-US', { maximumFractionDigits: 0 })
  if (n >= 1)    return '$' + n.toFixed(4)
  return '$' + n.toFixed(6)
}

// ─── Component ────────────────────────────────────────────────────────────────
const TradingChart: React.FC<TradingChartProps> = ({ symbol = 'BTC/USDT', timeframe = '1h' }) => {
  const chartDiv  = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const chartRef  = useRef<IChartApi | null>(null)
  const candleRef = useRef<ISeriesApi<'Candlestick'> | null>(null)
  const volRef    = useRef<ISeriesApi<'Histogram'> | null>(null)
  const plRef     = useRef<any[]>([])
  const zonesRef  = useRef<AmdZone[]>([])
  const wsRef     = useRef<WebSocket | null>(null)       // Binance WS
  const rafRef    = useRef<number>(0)
  const initializedRef = useRef(false)                   // fitContent guard

  const [ready,        setReady]        = useState(false)
  const [loading,      setLoading]      = useState(false)
  const [error,        setError]        = useState('')
  const [lastPrice,    setLastPrice]    = useState<number|null>(null)
  const [pct,          setPct]          = useState<number|null>(null)
  const [signals,      setSignals]      = useState<SignalLevel[]>([])
  const [counts,       setCounts]       = useState({ long:0, short:0 })
  const [currentPhase, setCurrentPhase] = useState<string>('')
  const [wsConnected,  setWsConnected]  = useState(false)

  const binSym = symbol.replace('/', '').toLowerCase()   // btcusdt

  // ── Canvas: draw AMD zone boxes ───────────────────────────────────────────
  const drawZones = useCallback(() => {
    const chart  = chartRef.current
    const canvas = canvasRef.current
    const el     = chartDiv.current
    if (!chart || !canvas || !el || !candleRef.current) return

    const W = el.clientWidth, H = el.clientHeight
    canvas.width = W; canvas.height = H
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, W, H)

    const ts = chart.timeScale()
    zonesRef.current.forEach(zone => {
      const cfg = PHASE_COLORS[zone.phase]; if (!cfg) return
      try {
        const x1 = ts.timeToCoordinate(Math.floor(new Date(zone.start_time).getTime()/1000) as Time)
        const x2 = ts.timeToCoordinate(Math.floor(new Date(zone.end_time).getTime()/1000) as Time)
        const y1 = (candleRef.current as any).priceToCoordinate(zone.zone_high)
        const y2 = (candleRef.current as any).priceToCoordinate(zone.zone_low)
        if (x1==null||x2==null||y1==null||y2==null) return
        const rx=Math.min(x1,x2)-2, ry=Math.min(y1,y2), rw=Math.abs(x2-x1)+4, rh=Math.abs(y2-y1)
        if (rw<2||rh<2) return
        ctx.fillStyle = cfg.fill
        ctx.fillRect(rx, ry, rw, rh)
        ctx.strokeStyle = cfg.border; ctx.lineWidth = 1.5; ctx.setLineDash([])
        ctx.strokeRect(rx, ry, rw, rh)
        // label tag
        ctx.fillStyle = cfg.border
        ctx.fillRect(rx, ry, 22, 15)
        ctx.fillStyle = '#000'; ctx.font = 'bold 9px monospace'
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle'
        ctx.fillText(cfg.label, rx+11, ry+7.5)
      } catch(_) {}
    })
  }, [])

  const scheduleRedraw = useCallback(() => {
    cancelAnimationFrame(rafRef.current)
    rafRef.current = requestAnimationFrame(drawZones)
  }, [drawZones])

  // ── Create chart (once) ───────────────────────────────────────────────────
  useLayoutEffect(() => {
    const el = chartDiv.current; if (!el) return

    const chart = createChart(el, {
      layout: { background:{ type:ColorType.Solid, color:'#0b1120' }, textColor:'#7a8fa6', fontSize:11 },
      grid:   { vertLines:{ color:'#0f1c2e' }, horzLines:{ color:'#0f1c2e' } },
      crosshair: {
        vertLine:{ color:'#2a3d52', labelBackgroundColor:'#1a2a3a' },
        horzLine:{ color:'#2a3d52', labelBackgroundColor:'#1a2a3a' },
      },
      rightPriceScale: { borderColor:'#1a2a3a', scaleMargins:{ top:0.08, bottom:0.12 } },
      timeScale: { borderColor:'#1a2a3a', timeVisible:true, secondsVisible:false, rightOffset:8, barSpacing:8 },
      width:  el.clientWidth  || 800,
      height: el.clientHeight || 400,
    })

    const candle = chart.addCandlestickSeries({
      upColor:'#26a69a', downColor:'#ef5350', borderVisible:false,
      wickUpColor:'#26a69a', wickDownColor:'#ef5350',
    })
    const vol = chart.addHistogramSeries({ priceFormat:{ type:'volume' }, priceScaleId:'vol' })
    chart.priceScale('vol').applyOptions({ scaleMargins:{ top:0.88, bottom:0 } })

    chartRef.current  = chart
    candleRef.current = candle
    volRef.current    = vol
    initializedRef.current = false
    setReady(true)

    chart.timeScale().subscribeVisibleTimeRangeChange(scheduleRedraw)
    chart.subscribeCrosshairMove(scheduleRedraw)

    const ro = new ResizeObserver(() => {
      chart.applyOptions({ width: el.clientWidth, height: el.clientHeight })
      scheduleRedraw()
    })
    ro.observe(el)

    return () => {
      cancelAnimationFrame(rafRef.current)
      ro.disconnect()
      chart.remove()
      chartRef.current = candleRef.current = volRef.current = null
      setReady(false)
    }
  }, [scheduleRedraw])

  // ── Price lines ───────────────────────────────────────────────────────────
  const clearLines = useCallback(() => {
    plRef.current.forEach(l => { try { candleRef.current?.removePriceLine(l) } catch(_) {} })
    plRef.current = []
  }, [])

  const drawLines = useCallback((sig: SignalLevel) => {
    if (!candleRef.current) return
    clearLines()
    const isShort = sig.type === 'short'
    const defs = [
      { price:sig.sl,     color:'#ff4444',                                 title:`SL ${fp(sig.sl)}`,         style:LineStyle.Dashed,       width:1 },
      { price:sig.entry,  color:isShort?'#ffaa00':'#00ccff',               title:`${isShort?'▼':'▲'} Entry ${fp(sig.entry)}`, style:LineStyle.Solid, width:2 },
      { price:sig.tp1,    color:'#00cc88',                                 title:`TP1 ${fp(sig.tp1)}`,        style:LineStyle.Dashed,       width:1 },
      { price:sig.tp2,    color:'#00ff88',                                 title:`TP2 ${fp(sig.tp2)}`,        style:LineStyle.LargeDashed,  width:1 },
      { price:sig.obHigh, color:isShort?'rgba(255,68,68,0.4)':'rgba(0,200,136,0.4)', title:`OB↑ ${fp(sig.obHigh)}`, style:LineStyle.SparseDotted, width:1 },
      { price:sig.obLow,  color:isShort?'rgba(255,68,68,0.4)':'rgba(0,200,136,0.4)', title:`OB↓ ${fp(sig.obLow)}`,  style:LineStyle.SparseDotted, width:1 },
    ]
    defs.forEach(d => {
      const pl = candleRef.current!.createPriceLine({ price:d.price, color:d.color, lineWidth:d.width as any, lineStyle:d.style, axisLabelVisible:true, title:d.title })
      plRef.current.push(pl)
    })
  }, [clearLines])

  // ── Load AMD overlay (signals + zones) — called once after klines load ────
  const loadAMD = useCallback(async (bars: KlineBar[], candles: CandlestickData<Time>[]) => {
    try {
      const ar   = await axios.post('/api/v1/analysis/amd', { symbol, timeframe })
      const data = ar.data?.data ?? {}
      const atr  = calcATR(bars)
      const times = candles.map(c => c.time as number)
      const cp    = candles[candles.length - 1].close

      // OB signals
      const obs: OrderBlock[] = data.order_blocks ?? []
      const bullish = obs.filter((o: OrderBlock) => o.type === 'bullish')
      const bearish = obs.filter((o: OrderBlock) => o.type === 'bearish')
      const built: SignalLevel[] = []
      ;[...bearish.slice(0,4), ...bullish.slice(0,4)].forEach(ob => {
        const s = buildSignal(ob, cp, atr, ob.type==='bearish' ? bullish : bearish)
        if (!s) return
        built.push({ ...s, time: snapTime(Math.floor(new Date(ob.open_time).getTime()/1000), times) as Time })
      })

      // Markers: OB + FVG
      const markers: SeriesMarker<Time>[] = built.map(sig => ({
        time: sig.time,
        position: sig.type==='short' ? 'aboveBar' : 'belowBar',
        color:    sig.type==='short' ? '#ef5350'  : '#26a69a',
        shape:    sig.type==='short' ? 'arrowDown' : 'arrowUp',
        text:     sig.type==='short' ? `SHORT SL:${fp(sig.sl)} TP1:${fp(sig.tp1)}` : `LONG SL:${fp(sig.sl)} TP1:${fp(sig.tp1)}`,
        size: Math.min(sig.strength, 3),
      }))
      ;(data.fair_value_gaps ?? []).slice(0,3).forEach((f: any) => {
        const t = snapTime(Math.floor(new Date(f.timestamp).getTime()/1000), times)
        markers.push({ time:t as Time, position:f.direction==='up'?'belowBar':'aboveBar', color:f.direction==='up'?'#00b8d9':'#ff8800', shape:'circle', text:`FVG${f.direction==='up'?'↑':'↓'}`, size:1 })
      })
      markers.sort((a,b) => (a.time as number)-(b.time as number))
      candleRef.current?.setMarkers(markers)

      const latest = [...built].sort((a,b) => (b.time as number)-(a.time as number))[0]
      if (latest) drawLines(latest)
      setSignals(built)
      setCounts({ long:built.filter(s=>s.type==='long').length, short:built.filter(s=>s.type==='short').length })
      setCurrentPhase(data.current_phase ?? '')

      // AMD zones for canvas
      const zones: AmdZone[] = (data.phase_history ?? []).filter((z: any) => z.phase && z.start_time && z.end_time)
      zonesRef.current = zones
      scheduleRedraw()
    } catch(_) {}
  }, [symbol, timeframe, drawLines, scheduleRedraw])

  // ── Initial REST load (runs once per symbol/timeframe) ────────────────────
  const initialLoad = useCallback(async () => {
    const candle = candleRef.current; const vol = volRef.current
    if (!candle || !vol) return
    setLoading(true); setError('')
    try {
      const kr = await axios.get(`/api/v1/prices/klines/${binSym.toUpperCase()}`, {
        params: { interval: TF_MAP[timeframe] ?? '1h', limit: 300 },
      })
      const bars: KlineBar[] = kr.data?.data ?? []
      if (!bars.length) throw new Error('Kline verisi boş')

      const candles: CandlestickData<Time>[] = bars.map(b => ({
        time: Math.floor(new Date(b.timestamp).getTime()/1000) as Time,
        open:b.open, high:b.high, low:b.low, close:b.close,
      }))
      candle.setData(candles)
      vol.setData(bars.map(b => ({
        time: Math.floor(new Date(b.timestamp).getTime()/1000) as Time,
        value:b.volume,
        color:b.close>=b.open?'rgba(38,166,154,0.3)':'rgba(239,83,80,0.3)',
      })))

      // fitContent only on first load — never again
      if (!initializedRef.current) {
        chartRef.current?.timeScale().fitContent()
        initializedRef.current = true
      }

      const last = candles[candles.length-1], first = candles[0]
      setLastPrice(last.close)
      setPct(((last.close - first.open) / first.open) * 100)

      // Load AMD overlay without blocking
      loadAMD(bars, candles)
    } catch (e: any) {
      setError(e?.message ?? 'Veri hatası')
    } finally {
      setLoading(false)
    }
  }, [binSym, timeframe, loadAMD])

  // ── Binance WebSocket: live kline updates ─────────────────────────────────
  const connectBinanceWS = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }

    const wsInterval = TF_WS[timeframe] ?? '1h'
    const url = `wss://stream.binance.com:9443/ws/${binSym}@kline_${wsInterval}`

    let ws: WebSocket
    try {
      ws = new WebSocket(url)
    } catch(_) { return }

    ws.onopen = () => {
      setWsConnected(true)
    }

    ws.onclose = () => {
      setWsConnected(false)
      // Reconnect after 5s
      setTimeout(() => {
        if (wsRef.current === ws) connectBinanceWS()
      }, 5000)
    }

    ws.onerror = () => {
      setWsConnected(false)
    }

    ws.onmessage = (event) => {
      try {
        const msg  = JSON.parse(event.data)
        const k    = msg.k
        if (!k) return

        const bar: CandlestickData<Time> = {
          time:  Math.floor(k.t / 1000) as Time,
          open:  parseFloat(k.o),
          high:  parseFloat(k.h),
          low:   parseFloat(k.l),
          close: parseFloat(k.c),
        }
        const vol = {
          time:  Math.floor(k.t / 1000) as Time,
          value: parseFloat(k.v),
          color: parseFloat(k.c) >= parseFloat(k.o) ? 'rgba(38,166,154,0.3)' : 'rgba(239,83,80,0.3)',
        }

        // update() appends or updates last bar — no full redraw, no fitContent
        candleRef.current?.update(bar)
        volRef.current?.update(vol)
        setLastPrice(parseFloat(k.c))
        scheduleRedraw()    // zones may need repositioning
      } catch(_) {}
    }

    wsRef.current = ws
  }, [binSym, timeframe, scheduleRedraw])

  // ── Bootstrap: initial load + WS ─────────────────────────────────────────
  useEffect(() => {
    if (!ready) return
    initialLoad()
    connectBinanceWS()

    return () => {
      if (wsRef.current) { wsRef.current.close(); wsRef.current = null }
    }
  }, [ready, initialLoad, connectBinanceWS])

  // ── Derived ───────────────────────────────────────────────────────────────
  const isUp      = (pct ?? 0) >= 0
  const topSignal = signals.length
    ? [...signals].sort((a,b) => (b.time as number)-(a.time as number))[0]
    : null

  return (
    <Box sx={{ height:'100%', display:'flex', flexDirection:'column', background:'#0b1120', overflow:'hidden' }}>

      {/* ── Top bar ── */}
      <Box sx={{ display:'flex', alignItems:'center', gap:1.5, px:1.5, py:0.7, borderBottom:'1px solid #0f1c2e', flexShrink:0 }}>
        <Typography sx={{ color:'#c8d8e8', fontSize:'13px', fontWeight:700 }}>{symbol}</Typography>
        <Typography sx={{ color:'#3a5268', fontSize:'11px' }}>{timeframe}</Typography>
        {lastPrice !== null && <>
          <Typography sx={{ color:'#e8eef4', fontSize:'15px', fontWeight:700, fontFamily:'monospace', ml:0.5 }}>
            {fp(lastPrice)}
          </Typography>
          <Chip label={`${isUp?'+':''}${(pct??0).toFixed(2)}%`} size="small"
            sx={{ background:isUp?'rgba(38,166,154,0.18)':'rgba(239,83,80,0.18)', color:isUp?'#26a69a':'#ef5350', fontSize:'10px', fontWeight:700, height:18 }} />
        </>}

        <Box sx={{ flex:1 }} />

        {/* WS connection dot */}
        <Tooltip title={wsConnected ? 'Binance WS bağlı' : 'WS bağlanıyor...'}>
          <Box sx={{ width:7, height:7, borderRadius:'50%', background: wsConnected?'#26a69a':'#666', mr:0.5,
            boxShadow: wsConnected?'0 0 6px #26a69a':'none' }} />
        </Tooltip>

        {/* AMD phase badge */}
        {currentPhase && currentPhase !== 'none' && (() => {
          const cfg = PHASE_COLORS[currentPhase as keyof typeof PHASE_COLORS]
          return cfg ? (
            <Chip
              label={cfg.label==='A'?'● Accumulation':cfg.label==='M'?'▲ Manipulation':'▼ Distribution'}
              size="small"
              sx={{ background:cfg.fill.replace('0.10','0.2'), color:cfg.text, fontSize:'10px', fontWeight:700, height:20, border:`1px solid ${cfg.border}` }}
            />
          ) : null
        })()}

        {(counts.long + counts.short) > 0 && (
          <Box sx={{ display:'flex', gap:0.6 }}>
            {counts.long  > 0 && <Chip label={`▲ ${counts.long} LONG`}  size="small" sx={{ background:'rgba(38,166,154,0.15)', color:'#26a69a', fontSize:'9px', height:18 }} />}
            {counts.short > 0 && <Chip label={`▼ ${counts.short} SHORT`} size="small" sx={{ background:'rgba(239,83,80,0.15)',  color:'#ef5350', fontSize:'9px', height:18 }} />}
          </Box>
        )}

        <Tooltip title="Yenile (AMD + geçmiş veri)">
          <IconButton size="small" onClick={() => { initializedRef.current=false; initialLoad() }} disabled={loading}
            sx={{ color:'#334455', p:0.4, '&:hover':{ color:'#88aacc' } }}>
            <RefreshIcon sx={{ fontSize:14 }} />
          </IconButton>
        </Tooltip>
      </Box>

      {/* ── Signal bar ── */}
      {topSignal && (
        <Box sx={{ display:'flex', alignItems:'center', flexShrink:0,
          borderBottom:`1px solid ${topSignal.type==='short'?'#3a1515':'#0e2a1e'}`,
          background: topSignal.type==='short'?'rgba(239,83,80,0.07)':'rgba(38,166,154,0.07)' }}>
          <Box sx={{ px:1.5, py:0.8, alignSelf:'stretch', display:'flex', alignItems:'center',
            background:topSignal.type==='short'?'#ef5350':'#26a69a', minWidth:64 }}>
            <Typography sx={{ color:'#fff', fontSize:'11px', fontWeight:800, letterSpacing:1 }}>
              {topSignal.type==='short'?'▼ SHORT':'▲ LONG'}
            </Typography>
          </Box>
          {[
            { label:'Entry',     val:topSignal.entry, color:topSignal.type==='short'?'#ffaa00':'#00ccff' },
            { label:'Stop Loss', val:topSignal.sl,    color:'#ff4444' },
            { label:'TP 1',      val:topSignal.tp1,   color:'#26a69a' },
            { label:'TP 2',      val:topSignal.tp2,   color:'#00e676' },
            { label:'R:R',       val:null,            color:'#8899aa', rr:topSignal.rr },
          ].map((item, i) => (
            <Box key={i} sx={{ px:1.5, py:0.6, borderRight:'1px solid rgba(255,255,255,0.05)', display:'flex', flexDirection:'column' }}>
              <Typography sx={{ color:'#3a5268', fontSize:'9px', letterSpacing:0.5, lineHeight:1 }}>{item.label}</Typography>
              <Typography sx={{ color:item.color, fontSize:'12px', fontWeight:700, fontFamily:'monospace', lineHeight:1.4 }}>
                {item.val !== null ? fp(item.val) : `1 : ${(item.rr??0).toFixed(1)}`}
              </Typography>
            </Box>
          ))}
        </Box>
      )}

      {/* ── Chart area ── */}
      <Box sx={{ flex:1, position:'relative', minHeight:240, overflow:'hidden' }}>
        {loading && (
          <Box sx={{ position:'absolute', inset:0, zIndex:20, display:'flex', alignItems:'center', justifyContent:'center', background:'rgba(11,17,32,0.65)' }}>
            <CircularProgress size={26} sx={{ color:'#00aaff' }} />
          </Box>
        )}
        {error && !loading && (
          <Box sx={{ position:'absolute', inset:0, zIndex:20, display:'flex', alignItems:'center', justifyContent:'center' }}>
            <Typography sx={{ color:'#ef5350', fontSize:'12px' }}>{error}</Typography>
          </Box>
        )}
        <div ref={chartDiv} style={{ position:'absolute', inset:0, width:'100%', height:'100%' }} />
        <canvas ref={canvasRef} style={{ position:'absolute', inset:0, pointerEvents:'none', zIndex:5 }} />
      </Box>

      {/* ── Legend ── */}
      <Box sx={{ display:'flex', gap:1.5, px:1.5, py:0.4, borderTop:'1px solid #0f1c2e', flexShrink:0, flexWrap:'wrap' }}>
        {([
          { c:'#00e5ff', label:'■ Accum.',   box:true },
          { c:'#ff9800', label:'■ Manip.',    box:true },
          { c:'#ef5350', label:'■ Distrib.',  box:true },
          { c:'#26a69a', label:'▲ Long OB' },
          { c:'#ef5350', label:'▼ Short OB' },
          { c:'#ff4444', label:'SL',  dash:true },
          { c:'#26a69a', label:'TP1', dash:true },
          { c:'#00e676', label:'TP2', dash:true },
          { c:'#00b8d9', label:'FVG↑' },
          { c:'#ff8800', label:'FVG↓' },
        ] as any[]).map(item => (
          <Box key={item.label} sx={{ display:'flex', alignItems:'center', gap:0.5 }}>
            {item.box
              ? <Box sx={{ width:9, height:9, border:`1.5px solid ${item.c}`, background:`${item.c}22` }} />
              : <Box sx={{ width:14, height:0, borderBottom:`1.5px ${item.dash?'dashed':'solid'} ${item.c}` }} />}
            <Typography sx={{ color:'#2a3d52', fontSize:'9px' }}>{item.label}</Typography>
          </Box>
        ))}
      </Box>
    </Box>
  )
}

export default TradingChart

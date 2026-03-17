import React, { useEffect, useState, useCallback, useRef } from 'react'
import {
  Box, Typography, Chip, CircularProgress, Tooltip,
} from '@mui/material'
import {
  createChart, ColorType, LineStyle, IChartApi, ISeriesApi, Time,
} from 'lightweight-charts'
import axios from 'axios'

// ─── Types ────────────────────────────────────────────────────────────────────
interface Signal {
  id:               number
  timestamp:        string
  type:             'long' | 'short'
  entry:            number
  sl:               number
  tp1:              number
  tp2:              number
  sl_pct:           number
  tp1_pct:          number
  tp2_pct:          number
  outcome:          'tp1' | 'tp2' | 'sl' | 'open'
  exit_price:       number | null
  exit_candle:      number | null
  pnl_pct:          number
  rr:               number
  confluence_score: number
  sources:          string[]
}

interface EquityPoint {
  timestamp: string
  equity:    number
  pnl_pct:   number
  outcome:   string
}

interface Stats {
  total:         number
  wins:          number
  losses:        number
  open:          number
  win_rate:      number
  total_pnl:     number
  avg_win:       number
  avg_loss:      number
  profit_factor: number
}

interface SignalPerformanceProps {
  symbol?:    string
  timeframe?: string
}

const OUTCOME_COLOR: Record<string, string> = {
  tp2:  '#00e676',
  tp1:  '#26a69a',
  sl:   '#ef5350',
  open: '#ff9800',
}

const OUTCOME_LABEL: Record<string, string> = {
  tp2: 'TP2 ✓', tp1: 'TP1 ✓', sl: 'SL ✗', open: 'Açık',
}

function fp(n: number, d = 2) {
  return '$' + n.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d })
}

// ─── Component ────────────────────────────────────────────────────────────────
const SignalPerformance: React.FC<SignalPerformanceProps> = ({
  symbol = 'BTC/USDT', timeframe = '1h',
}) => {
  const chartDiv   = useRef<HTMLDivElement>(null)
  const chartRef   = useRef<IChartApi | null>(null)
  const equityRef  = useRef<ISeriesApi<'Line'> | null>(null)
  const pnlRef     = useRef<ISeriesApi<'Histogram'> | null>(null)

  const [signals,  setSignals]  = useState<Signal[]>([])
  const [stats,    setStats]    = useState<Stats | null>(null)
  const [loading,  setLoading]  = useState(true)
  const [hovered,  setHovered]  = useState<Signal | null>(null)

  const binSym = symbol.replace('/', '')

  // ── Create chart ──────────────────────────────────────────────────────────
  useEffect(() => {
    const el = chartDiv.current; if (!el) return

    const chart = createChart(el, {
      layout:  { background: { type: ColorType.Solid, color: '#0b1120' }, textColor: '#7a8fa6', fontSize: 10 },
      grid:    { vertLines: { color: '#0f1c2e' }, horzLines: { color: '#0f1c2e' } },
      crosshair: {
        vertLine: { color: '#2a3d52', labelBackgroundColor: '#1a2a3a' },
        horzLine: { color: '#2a3d52', labelBackgroundColor: '#1a2a3a' },
      },
      rightPriceScale: { borderColor: '#1a2a3a', scaleMargins: { top: 0.1, bottom: 0.3 } },
      timeScale: { borderColor: '#1a2a3a', timeVisible: true, secondsVisible: false },
      width:  el.clientWidth  || 600,
      height: el.clientHeight || 260,
    })

    // Equity curve (line)
    const equity = chart.addLineSeries({
      color:          '#00d4ff',
      lineWidth:      2,
      lineStyle:      LineStyle.Solid,
      lastValueVisible: true,
      priceLineVisible: false,
      title:          'Equity %',
    })

    // PnL per trade (histogram)
    const pnl = chart.addHistogramSeries({
      color:        '#26a69a',
      priceScaleId: 'pnl',
      priceFormat:  { type: 'percent', precision: 2, minMove: 0.01 },
    })
    chart.priceScale('pnl').applyOptions({ scaleMargins: { top: 0.7, bottom: 0 } })

    chartRef.current   = chart
    equityRef.current  = equity
    pnlRef.current     = pnl

    const ro = new ResizeObserver(() => {
      chart.applyOptions({ width: el.clientWidth, height: el.clientHeight })
    })
    ro.observe(el)

    return () => { ro.disconnect(); chart.remove(); chartRef.current = null }
  }, [])

  // ── Fetch performance data ────────────────────────────────────────────────
  const fetchData = useCallback(async () => {
    setLoading(true)
    try {
      const res = await axios.get('/api/v1/signals/performance', {
        params: { symbol: binSym, interval: timeframe, limit: 300 },
      })
      const d = res.data?.data
      if (!d) return

      setSignals(d.signals)
      setStats(d.stats)

      // Feed equity curve to chart
      const equityData = (d.equity_curve as EquityPoint[]).map(p => ({
        time:  Math.floor(new Date(p.timestamp).getTime() / 1000) as Time,
        value: p.equity,
      }))
      const pnlData = (d.equity_curve as EquityPoint[]).map(p => ({
        time:  Math.floor(new Date(p.timestamp).getTime() / 1000) as Time,
        value: p.pnl_pct,
        color: p.pnl_pct >= 0 ? 'rgba(38,166,154,0.7)' : 'rgba(239,83,80,0.7)',
      }))

      equityRef.current?.setData(equityData)
      pnlRef.current?.setData(pnlData)
      chartRef.current?.timeScale().fitContent()

      // Markers on equity line for each trade
      equityRef.current?.setMarkers(
        (d.equity_curve as EquityPoint[]).map(p => ({
          time:     Math.floor(new Date(p.timestamp).getTime() / 1000) as Time,
          position: p.pnl_pct >= 0 ? 'belowBar' : 'aboveBar' as const,
          color:    OUTCOME_COLOR[p.outcome] ?? '#888',
          shape:    p.pnl_pct >= 0 ? 'arrowUp' : 'arrowDown' as const,
          size:     1,
        }))
      )
    } catch (_) {}
    finally { setLoading(false) }
  }, [binSym, timeframe])

  useEffect(() => { fetchData() }, [fetchData])

  // ── Render ────────────────────────────────────────────────────────────────
  const recentSignals = [...signals].reverse().slice(0, 20)

  return (
    <Box sx={{ height: '100%', display: 'flex', flexDirection: 'column', background: '#0b1120', overflow: 'hidden' }}>

      {/* ── Stats bar ── */}
      {stats && (
        <Box sx={{
          display: 'flex', gap: 0, flexShrink: 0,
          borderBottom: '1px solid #0f1c2e', overflowX: 'auto',
        }}>
          {[
            { label: 'Toplam',        val: stats.total,         color: '#7a8fa6' },
            { label: 'Kazanç',        val: stats.wins,          color: '#26a69a' },
            { label: 'Kayıp',         val: stats.losses,        color: '#ef5350' },
            { label: 'Açık',          val: stats.open,          color: '#ff9800' },
            { label: 'Win Rate',      val: `${stats.win_rate}%`, color: stats.win_rate >= 50 ? '#26a69a' : '#ef5350' },
            { label: 'Toplam PnL',    val: `${stats.total_pnl > 0 ? '+' : ''}${stats.total_pnl}%`, color: stats.total_pnl >= 0 ? '#26a69a' : '#ef5350' },
            { label: 'Ort. Kazanç',   val: `+${stats.avg_win}%`,  color: '#26a69a' },
            { label: 'Ort. Kayıp',    val: `${stats.avg_loss}%`,  color: '#ef5350' },
            { label: 'Profit Factor', val: stats.profit_factor,  color: stats.profit_factor >= 1.5 ? '#26a69a' : '#ff9800' },
          ].map(item => (
            <Box key={item.label} sx={{
              px: 1.2, py: 0.6, borderRight: '1px solid #0f1c2e',
              display: 'flex', flexDirection: 'column', flexShrink: 0,
            }}>
              <Typography sx={{ color: '#2a3d52', fontSize: '8px', letterSpacing: 0.5 }}>{item.label}</Typography>
              <Typography sx={{ color: item.color, fontSize: '12px', fontWeight: 700, fontFamily: 'monospace' }}>
                {item.val}
              </Typography>
            </Box>
          ))}
        </Box>
      )}

      {/* ── Equity chart ── */}
      <Box sx={{ position: 'relative', height: 200, flexShrink: 0 }}>
        {loading && (
          <Box sx={{ position: 'absolute', inset: 0, zIndex: 10, display: 'flex', alignItems: 'center', justifyContent: 'center', background: 'rgba(11,17,32,0.7)' }}>
            <CircularProgress size={22} sx={{ color: '#00aaff' }} />
          </Box>
        )}
        <div ref={chartDiv} style={{ width: '100%', height: '100%' }} />
      </Box>

      {/* ── Signal table ── */}
      <Box sx={{ flex: 1, overflow: 'hidden', display: 'flex', flexDirection: 'column' }}>
        {/* Table header */}
        <Box sx={{
          display: 'grid',
          gridTemplateColumns: '86px 46px 76px 76px 76px 50px 58px 70px',
          px: 1, py: 0.4, borderBottom: '1px solid #0f1c2e',
          borderTop: '1px solid #0f1c2e', flexShrink: 0,
        }}>
          {['Tarih', 'Yön', 'Giriş', 'SL', 'TP1', 'R:R', 'Score', 'Sonuç'].map(h => (
            <Typography key={h} sx={{ color: '#2a3d52', fontSize: '9px', letterSpacing: 0.5 }}>{h}</Typography>
          ))}
        </Box>

        {/* Rows */}
        <Box sx={{
          flex: 1, overflowY: 'auto',
          '&::-webkit-scrollbar': { width: 3 },
          '&::-webkit-scrollbar-thumb': { background: '#1e2a3a', borderRadius: 2 },
        }}>
          {recentSignals.map(sig => (
            <Box key={sig.id}>
            <Box
              onClick={() => setHovered(hovered?.id === sig.id ? null : sig)}
              sx={{
                display: 'grid',
                gridTemplateColumns: '86px 46px 76px 76px 76px 50px 58px 70px',
                px: 1, py: 0.5,
                background: hovered?.id === sig.id ? 'rgba(255,255,255,0.05)' : 'transparent',
                borderBottom: '1px solid rgba(255,255,255,0.025)',
                cursor: 'pointer',
                borderLeft: `2px solid ${sig.type === 'long' ? '#26a69a' : '#ef5350'}`,
                '&:hover': { background: 'rgba(255,255,255,0.03)' },
              }}
            >
              {/* Tarih */}
              <Typography sx={{ color: '#445566', fontSize: '10px', fontFamily: 'monospace' }}>
                {sig.timestamp.slice(5, 16).replace('T', ' ')}
              </Typography>

              {/* Yön */}
              <Typography sx={{ color: sig.type === 'long' ? '#26a69a' : '#ef5350', fontSize: '10px', fontWeight: 700 }}>
                {sig.type === 'long' ? '▲ L' : '▼ S'}
              </Typography>

              {/* Giriş */}
              <Typography sx={{ color: '#c8d8e8', fontSize: '10px', fontFamily: 'monospace' }}>
                {fp(sig.entry, 0)}
              </Typography>

              {/* SL */}
              <Box>
                <Typography sx={{ color: '#ef5350', fontSize: '10px', fontFamily: 'monospace' }}>
                  {fp(sig.sl, 0)}
                </Typography>
                <Typography sx={{ color: '#3a5268', fontSize: '8px' }}>
                  -{sig.sl_pct.toFixed(2)}%
                </Typography>
              </Box>

              {/* TP1 */}
              <Box>
                <Typography sx={{ color: '#26a69a', fontSize: '10px', fontFamily: 'monospace' }}>
                  {fp(sig.tp1, 0)}
                </Typography>
                <Typography sx={{ color: '#3a5268', fontSize: '8px' }}>
                  +{sig.tp1_pct.toFixed(2)}%
                </Typography>
              </Box>

              {/* R:R */}
              <Typography sx={{
                color: sig.rr >= 1.5 ? '#26a69a' : sig.rr >= 1 ? '#ff9800' : '#ef5350',
                fontSize: '10px', fontFamily: 'monospace', alignSelf: 'center',
              }}>
                1:{sig.rr}
              </Typography>

              {/* Confluence Score */}
              <Box sx={{ alignSelf: 'center' }}>
                <Box sx={{
                  width: 36, height: 36, borderRadius: '50%',
                  border: `2px solid ${(sig.confluence_score??0) >= 60 ? '#26a69a' : (sig.confluence_score??0) >= 40 ? '#ff9800' : '#445566'}`,
                  display: 'flex', alignItems: 'center', justifyContent: 'center',
                  background: 'rgba(0,0,0,0.3)',
                }}>
                  <Typography sx={{
                    fontSize: '9px', fontWeight: 700,
                    color: (sig.confluence_score??0) >= 60 ? '#26a69a' : (sig.confluence_score??0) >= 40 ? '#ff9800' : '#445566',
                  }}>
                    {sig.confluence_score ?? 0}
                  </Typography>
                </Box>
              </Box>

              {/* Sonuç */}
              <Box sx={{ display: 'flex', flexDirection: 'column', alignSelf: 'center' }}>
                <Typography sx={{ color: OUTCOME_COLOR[sig.outcome], fontSize: '9px', fontWeight: 700 }}>
                  {OUTCOME_LABEL[sig.outcome]}
                </Typography>
                <Typography sx={{
                  color: sig.pnl_pct >= 0 ? '#26a69a' : '#ef5350',
                  fontSize: '10px', fontFamily: 'monospace', fontWeight: 600,
                }}>
                  {sig.pnl_pct >= 0 ? '+' : ''}{sig.pnl_pct.toFixed(2)}%
                </Typography>
              </Box>
            </Box>

            {/* Expanded detail — sources */}
            {hovered?.id === sig.id && (sig.sources ?? []).length > 0 && (
              <Box sx={{
                px: 2, py: 0.8, background: 'rgba(0,212,255,0.04)',
                borderBottom: '1px solid #0f1c2e', borderLeft: `2px solid ${sig.type === 'long' ? '#26a69a' : '#ef5350'}`,
              }}>
                <Typography sx={{ color: '#3a5268', fontSize: '9px', mb: 0.4, letterSpacing: 0.5 }}>
                  CONFLUENCE SOURCES
                </Typography>
                {(sig.sources ?? []).map((src, i) => (
                  <Box key={i} sx={{ display: 'flex', alignItems: 'center', gap: 0.5, mb: 0.3 }}>
                    <Box sx={{ width: 4, height: 4, borderRadius: '50%', background: '#26a69a', flexShrink: 0 }} />
                    <Typography sx={{ color: '#556677', fontSize: '10px' }}>{src}</Typography>
                  </Box>
                ))}
                <Box sx={{ display: 'flex', gap: 2, mt: 0.5 }}>
                  <Typography sx={{ color: '#3a5268', fontSize: '9px' }}>
                    SL: {fp(sig.sl, 0)} (-{sig.sl_pct.toFixed(2)}%)
                  </Typography>
                  <Typography sx={{ color: '#3a5268', fontSize: '9px' }}>
                    TP1: {fp(sig.tp1, 0)} (+{sig.tp1_pct.toFixed(2)}%)
                  </Typography>
                  <Typography sx={{ color: '#3a5268', fontSize: '9px' }}>
                    TP2: {fp(sig.tp2, 0)} (+{sig.tp2_pct.toFixed(2)}%)
                  </Typography>
                </Box>
              </Box>
            )}
            </Box>
          ))}
        </Box>
      </Box>
    </Box>
  )
}

export default SignalPerformance

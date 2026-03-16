import React, { useState, useEffect } from 'react'
import { Box, Typography, CircularProgress } from '@mui/material'
import TrendingUpIcon from '@mui/icons-material/TrendingUp'
import TrendingDownIcon from '@mui/icons-material/TrendingDown'
import axios from 'axios'

interface TickerData {
  price: number
  change_24h: number
  change_24h_pct: number
  high_24h: number
  low_24h: number
  volume_24h: number
}

interface RealTimePricesProps {
  onSelectSymbol?: (symbol: string) => void
  onSymbolSelect?: (symbol: string) => void   // alias used by TradingDashboard
  selectedSymbol?: string
  tickers?: any                                // passed by TradingDashboard (unused here)
}

const COIN_COLORS: Record<string, string> = {
  'BTC/USDT': '#F7931A',
  'ETH/USDT': '#627EEA',
  'BNB/USDT': '#F3BA2F',
  'SOL/USDT': '#9945FF',
  'ADA/USDT': '#0088CC',
  'XRP/USDT': '#346AA9',
  'DOGE/USDT': '#C2A633',
  'DOT/USDT': '#E6007A',
  'AVAX/USDT': '#E84142',
  'LINK/USDT': '#2A5ADA',
  'UNI/USDT': '#FF007A',
  'MATIC/USDT': '#8247E5',
}

const RealTimePrices: React.FC<RealTimePricesProps> = ({
  onSelectSymbol,
  onSymbolSelect,
  selectedSymbol = 'BTC/USDT',
  tickers: _tickers,
}) => {
  const handleSelect = (sym: string) => {
    onSelectSymbol?.(sym)
    onSymbolSelect?.(sym)
  }
  const [prices, setPrices] = useState<Record<string, TickerData>>({})
  const [loading, setLoading] = useState(true)
  const [lastUpdate, setLastUpdate] = useState('')

  const fetchPrices = async () => {
    try {
      const res = await axios.get('/api/v1/prices/live')
      if (res.data?.data) {
        setPrices(res.data.data)
        setLastUpdate(new Date().toLocaleTimeString('tr-TR'))
      }
    } catch (_) {
      // silent fail
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchPrices()
    const interval = setInterval(fetchPrices, 3000)
    return () => clearInterval(interval)
  }, [])

  const formatPrice = (p: number) => {
    if (p >= 1000) return p.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
    if (p >= 1)    return p.toFixed(4)
    return p.toFixed(6)
  }

  const formatVol = (v: number) => {
    if (v >= 1e9) return `${(v / 1e9).toFixed(1)}B`
    if (v >= 1e6) return `${(v / 1e6).toFixed(1)}M`
    if (v >= 1e3) return `${(v / 1e3).toFixed(0)}K`
    return v.toFixed(0)
  }

  if (loading) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '100%' }}>
        <CircularProgress size={24} sx={{ color: '#00d4ff' }} />
      </Box>
    )
  }

  return (
    <Box sx={{ height: '100%', display: 'flex', flexDirection: 'column' }}>

      {/* Column headers */}
      <Box sx={{
        display: 'grid', gridTemplateColumns: '1fr 90px 64px 50px',
        px: 1.5, py: 0.5, borderBottom: '1px solid #1a2333',
      }}>
        {['SYMBOL', 'PRICE', '24H%', 'VOL'].map(h => (
          <Typography key={h} sx={{ color: '#444', fontSize: '9px', letterSpacing: 1, textAlign: h !== 'SYMBOL' ? 'right' : 'left' }}>
            {h}
          </Typography>
        ))}
      </Box>

      {/* Rows */}
      <Box sx={{
        flex: 1, overflowY: 'auto',
        '&::-webkit-scrollbar': { width: 3 },
        '&::-webkit-scrollbar-thumb': { background: '#1e2a3a', borderRadius: 2 },
      }}>
        {Object.keys(prices).length === 0 ? (
          <Box sx={{ p: 2, textAlign: 'center' }}>
            <Typography sx={{ color: '#444', fontSize: '12px' }}>Veri bekleniyor...</Typography>
          </Box>
        ) : (
          Object.entries(prices).map(([sym, t]) => {
            const up      = t.change_24h_pct >= 0
            const sel     = sym === selectedSymbol
            const short   = sym.replace('/USDT', '')
            const color   = COIN_COLORS[sym] ?? '#00d4ff'

            return (
              <Box
                key={sym}
                onClick={() => handleSelect(sym)}
                sx={{
                  display: 'grid', gridTemplateColumns: '1fr 90px 64px 50px',
                  px: 1.5, py: 0.75,
                  cursor: 'pointer',
                  background: sel ? 'rgba(0,212,255,0.07)' : 'transparent',
                  borderLeft: `2px solid ${sel ? color : 'transparent'}`,
                  borderBottom: '1px solid rgba(255,255,255,0.025)',
                  '&:hover': { background: 'rgba(255,255,255,0.04)' },
                  transition: 'background 0.12s',
                }}
              >
                {/* Symbol */}
                <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.8 }}>
                  <Box sx={{
                    width: 6, height: 6, borderRadius: '50%',
                    background: color, flexShrink: 0,
                    boxShadow: sel ? `0 0 6px ${color}` : 'none',
                  }} />
                  <Box>
                    <Typography sx={{ color: sel ? '#fff' : '#c8c8c8', fontSize: '12px', fontWeight: 700, lineHeight: 1.1 }}>
                      {short}
                    </Typography>
                    <Typography sx={{ color: '#3a4a5a', fontSize: '9px' }}>USDT</Typography>
                  </Box>
                </Box>

                {/* Price */}
                <Typography sx={{
                  color: '#e8e8e8', fontSize: '12px', fontFamily: 'monospace',
                  textAlign: 'right', alignSelf: 'center',
                }}>
                  ${formatPrice(t.price)}
                </Typography>

                {/* 24h % */}
                <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: 0.2 }}>
                  {up
                    ? <TrendingUpIcon sx={{ fontSize: 11, color: '#26a69a' }} />
                    : <TrendingDownIcon sx={{ fontSize: 11, color: '#ef5350' }} />
                  }
                  <Typography sx={{
                    color: up ? '#26a69a' : '#ef5350',
                    fontSize: '11px', fontWeight: 600, fontFamily: 'monospace',
                  }}>
                    {up ? '+' : ''}{t.change_24h_pct.toFixed(2)}%
                  </Typography>
                </Box>

                {/* Volume */}
                <Typography sx={{
                  color: '#445566', fontSize: '10px', fontFamily: 'monospace',
                  textAlign: 'right', alignSelf: 'center',
                }}>
                  {formatVol(t.volume_24h)}
                </Typography>
              </Box>
            )
          })
        )}
      </Box>

      {/* Footer */}
      <Box sx={{ px: 1.5, py: 0.4, borderTop: '1px solid #1a2333' }}>
        <Typography sx={{ color: '#2a3a4a', fontSize: '9px' }}>
          Binance Live · {lastUpdate} · {Object.keys(prices).length} pairs
        </Typography>
      </Box>
    </Box>
  )
}

export default RealTimePrices

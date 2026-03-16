import { useState, useEffect } from 'react'
import axios from 'axios'

export const useMarketData = (_symbol: string = 'BTC/USDT') => {
  const [tickers, setTickers] = useState<Record<string, any>>({})
  const [prices, setPrices]   = useState<any[]>([])
  const [loading, setLoading] = useState(false)
  const [isConnected, setIsConnected] = useState(false)
  const [error, setError]     = useState<string | null>(null)

  useEffect(() => {
    const fetchData = async () => {
      setLoading(true)
      try {
        const res = await axios.get('/api/v1/prices/live')
        const data = res.data?.data ?? {}
        setTickers(data)
        setPrices(Object.entries(data).map(([sym, t]: [string, any]) => ({ symbol: sym, ...t })))
        setIsConnected(true)
        setError(null)
      } catch (e) {
        setIsConnected(false)
        setError('Failed to fetch market data')
      } finally {
        setLoading(false)
      }
    }
    fetchData()
    const interval = setInterval(fetchData, 5000)
    return () => clearInterval(interval)
  }, [_symbol])

  return { tickers, prices, loading, isConnected, error }
}

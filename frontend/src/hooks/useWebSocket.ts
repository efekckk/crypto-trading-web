import { useState, useEffect, useCallback } from 'react'

export const useWebSocket = (url: string) => {
  const [isConnected, setIsConnected] = useState(false)
  const [lastMessage, setLastMessage] = useState<any>(null)

  useEffect(() => {
    let ws: WebSocket | null = null
    try {
      ws = new WebSocket(url)
      ws.onopen = () => setIsConnected(true)
      ws.onclose = () => setIsConnected(false)
      ws.onerror = () => setIsConnected(false)
      ws.onmessage = (event) => {
        try {
          setLastMessage(JSON.parse(event.data))
        } catch {
          setLastMessage(event.data)
        }
      }
    } catch (e) {
      setIsConnected(false)
    }
    return () => {
      if (ws) ws.close()
    }
  }, [url])

  const sendMessage = useCallback((message: any) => {
    // WebSocket send not implemented in stub
  }, [])

  return { isConnected, lastMessage, sendMessage }
}

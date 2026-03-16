import React, { useState, useEffect } from 'react'
import { 
  Box, 
  Grid, 
  Paper, 
  Typography, 
  IconButton, 
  Select, 
  MenuItem, 
  FormControl, 
  Chip,
  Tabs,
  Tab,
  Fab,
} from '@mui/material'
import { Responsive, WidthProvider } from 'react-grid-layout'
import { 
  TrendingUp, 
  Assessment, 
  SwapHoriz, 
  Settings,
  Fullscreen,
  FullscreenExit,
  Analytics,
  Psychology,
  Timeline,
} from '@mui/icons-material'

import TradingChart from './TradingChart'
import MarketOverview from './MarketOverview'
import OrderBook from './OrderBook'
import TradingPanel from './TradingPanel'
import PositionsPanel from './PositionsPanel'
import AMDIndicator from './AMDIndicator'
import RealTimePrices from './RealTimePrices'
import QuantitativePanel from './QuantitativePanel'
import MarketMicrostructureChart from './MarketMicrostructureChart'
import PairsTradingPanel from './PairsTradingPanel'
import SignalPerformance from './SignalPerformance'

import { useMarketData } from '../hooks/useMarketData'
import { useWebSocket } from '../hooks/useWebSocket'

import 'react-grid-layout/css/styles.css'
import 'react-resizable/css/styles.css'

const ResponsiveGridLayout = WidthProvider(Responsive)

// Grid layout configurations for different screen sizes
const layouts = {
  lg: [
    { i: 'chart',       x: 0, y: 0,  w: 8, h: 14, minW: 6, minH: 8 },
    { i: 'prices',      x: 8, y: 0,  w: 4, h: 5,  minW: 3, minH: 3 },
    { i: 'orderbook',   x: 8, y: 5,  w: 4, h: 9,  minW: 3, minH: 6 },
    { i: 'performance', x: 0, y: 14, w: 8, h: 14, minW: 6, minH: 10 },
    { i: 'trading',     x: 8, y: 14, w: 4, h: 7,  minW: 3, minH: 6 },
    { i: 'positions',   x: 8, y: 21, w: 4, h: 7,  minW: 3, minH: 6 },
  ],
  md: [
    { i: 'chart', x: 0, y: 0, w: 6, h: 10 },
    { i: 'prices', x: 6, y: 0, w: 4, h: 5 },
    { i: 'orderbook', x: 6, y: 5, w: 4, h: 5 },
    { i: 'trading', x: 0, y: 10, w: 5, h: 8 },
    { i: 'positions', x: 5, y: 10, w: 5, h: 8 },
    { i: 'amd', x: 0, y: 18, w: 10, h: 6 },
  ],
  sm: [
    { i: 'chart', x: 0, y: 0, w: 6, h: 8 },
    { i: 'prices', x: 0, y: 8, w: 6, h: 4 },
    { i: 'orderbook', x: 0, y: 12, w: 6, h: 6 },
    { i: 'trading', x: 0, y: 18, w: 6, h: 8 },
    { i: 'positions', x: 0, y: 26, w: 6, h: 6 },
    { i: 'amd', x: 0, y: 32, w: 6, h: 6 },
  ],
  xs: [
    { i: 'chart', x: 0, y: 0, w: 4, h: 6 },
    { i: 'prices', x: 0, y: 6, w: 4, h: 3 },
    { i: 'orderbook', x: 0, y: 9, w: 4, h: 4 },
    { i: 'trading', x: 0, y: 13, w: 4, h: 6 },
    { i: 'positions', x: 0, y: 19, w: 4, h: 4 },
    { i: 'amd', x: 0, y: 23, w: 4, h: 4 },
  ]
}

const TradingDashboard: React.FC = () => {
  const [selectedSymbol, setSelectedSymbol] = useState('BTC/USDT')
  const [timeframe, setTimeframe] = useState('1h')
  const [fullscreenPanel, setFullscreenPanel] = useState<string | null>(null)
  const [activeTab, setActiveTab] = useState(0)
  
  const { tickers, isConnected } = useMarketData()
  const { lastMessage, sendMessage } = useWebSocket()

  useEffect(() => {
    // Subscribe to selected symbol when component mounts or symbol changes
    if (sendMessage && selectedSymbol) {
      sendMessage({
        type: 'subscribe',
        symbol: selectedSymbol,
        timeframe: timeframe
      })
    }

    // Cleanup subscription when component unmounts
    return () => {
      if (sendMessage && selectedSymbol) {
        sendMessage({
          type: 'unsubscribe', 
          symbol: selectedSymbol
        })
      }
    }
  }, [selectedSymbol, timeframe, sendMessage])

  const handleSymbolChange = (newSymbol: string) => {
    setSelectedSymbol(newSymbol)
  }

  const handleTimeframeChange = (newTimeframe: string) => {
    setTimeframe(newTimeframe)
  }

  const toggleFullscreen = (panelId: string) => {
    setFullscreenPanel(fullscreenPanel === panelId ? null : panelId)
  }

  const handleTabChange = (event: React.SyntheticEvent, newValue: number) => {
    setActiveTab(newValue)
  }

  const renderPanel = (panelId: string, children: React.ReactNode, title: string) => (
    <Paper
      sx={{
        height: '100%',
        display: 'flex',
        flexDirection: 'column',
        background: 'linear-gradient(145deg, #1e2431 0%, #232936 100%)',
        border: '1px solid #2a3441',
        overflow: 'hidden',
        position: fullscreenPanel === panelId ? 'fixed' : 'relative',
        top: fullscreenPanel === panelId ? 0 : 'auto',
        left: fullscreenPanel === panelId ? 0 : 'auto',
        right: fullscreenPanel === panelId ? 0 : 'auto',
        bottom: fullscreenPanel === panelId ? 0 : 'auto',
        zIndex: fullscreenPanel === panelId ? 9999 : 'auto',
      }}
      className="grid-item"
    >
      {/* Panel Header */}
      <Box
        sx={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          p: 1,
          borderBottom: '1px solid #2a3441',
          background: 'linear-gradient(90deg, #2a3441 0%, #34404d 100%)',
          minHeight: '40px'
        }}
        className="grid-item-header"
      >
        <Typography variant="body2" sx={{ fontWeight: 600, color: '#ffffff' }}>
          {title}
        </Typography>
        
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
          {/* Connection Status */}
          <Chip
            label={isConnected ? 'Live' : 'Offline'}
            size="small"
            color={isConnected ? 'success' : 'error'}
            variant="filled"
            sx={{ fontSize: '10px', height: '20px' }}
          />
          
          {/* Fullscreen Toggle */}
          <IconButton
            size="small"
            onClick={() => toggleFullscreen(panelId)}
            sx={{ color: '#b3b3b3', '&:hover': { color: '#ffffff' } }}
          >
            {fullscreenPanel === panelId ? <FullscreenExit /> : <Fullscreen />}
          </IconButton>
        </Box>
      </Box>
      
      {/* Panel Content */}
      <Box sx={{ flex: 1, overflow: 'auto', minHeight: 0 }}>
        {children}
      </Box>
    </Paper>
  )

  // Show fullscreen panel if one is selected
  if (fullscreenPanel) {
    const renderFullscreenContent = () => {
      switch (fullscreenPanel) {
        case 'chart':
          return (
            <TradingChart 
              symbol={selectedSymbol} 
              timeframe={timeframe}
              fullscreen={true}
            />
          )
        case 'prices':
          return <RealTimePrices tickers={tickers} onSymbolSelect={handleSymbolChange} />
        case 'orderbook':
          return <OrderBook symbol={selectedSymbol} />
        case 'trading':
          return <TradingPanel symbol={selectedSymbol} />
        case 'positions':
          return <PositionsPanel />
        case 'amd':
          return <AMDIndicator symbol={selectedSymbol} timeframe={timeframe} />
        default:
          return null
      }
    }

    return renderPanel(
      fullscreenPanel, 
      renderFullscreenContent(),
      fullscreenPanel.charAt(0).toUpperCase() + fullscreenPanel.slice(1)
    )
  }

  return (
    <Box sx={{ minHeight: '100%', p: 1, background: '#0d1421' }}>
      {/* Dashboard Header */}
      <Box 
        sx={{ 
          display: 'flex', 
          alignItems: 'center', 
          justifyContent: 'space-between',
          mb: 1,
          p: 1,
          background: 'linear-gradient(90deg, #1e2431 0%, #2a3441 100%)',
          borderRadius: 1,
          border: '1px solid #2a3441'
        }}
      >
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
          <Typography variant="h6" sx={{ color: '#ffffff', fontWeight: 600 }}>
            📊 Trading Platform
          </Typography>
          
          <Chip
            icon={<TrendingUp />}
            label={selectedSymbol}
            color="primary"
            variant="outlined"
            sx={{ fontWeight: 600 }}
          />
        </Box>

        <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
          {/* Symbol Selector */}
          <FormControl size="small" sx={{ minWidth: 140 }}>
            <Select
              value={selectedSymbol}
              onChange={(e) => handleSymbolChange(e.target.value)}
              sx={{ 
                color: '#ffffff',
                '& .MuiOutlinedInput-notchedOutline': { borderColor: '#2a3441' },
                '& .MuiSvgIcon-root': { color: '#b3b3b3' }
              }}
            >
              {['BTC/USDT', 'ETH/USDT', 'BNB/USDT', 'ADA/USDT', 'SOL/USDT'].map((symbol) => (
                <MenuItem key={symbol} value={symbol}>{symbol}</MenuItem>
              ))}
            </Select>
          </FormControl>

          {/* Timeframe Selector */}
          <FormControl size="small" sx={{ minWidth: 80 }}>
            <Select
              value={timeframe}
              onChange={(e) => handleTimeframeChange(e.target.value)}
              sx={{ 
                color: '#ffffff',
                '& .MuiOutlinedInput-notchedOutline': { borderColor: '#2a3441' },
                '& .MuiSvgIcon-root': { color: '#b3b3b3' }
              }}
            >
              {['1m', '5m', '15m', '1h', '4h', '1d'].map((tf) => (
                <MenuItem key={tf} value={tf}>{tf}</MenuItem>
              ))}
            </Select>
          </FormControl>
        </Box>
      </Box>

      {/* Navigation Tabs */}
      <Box sx={{ borderBottom: 1, borderColor: '#2a3441', mb: 2 }}>
        <Tabs 
          value={activeTab} 
          onChange={handleTabChange}
          textColor="primary"
          indicatorColor="primary"
          sx={{
            '& .MuiTab-root': { 
              color: '#b3b3b3',
              '&.Mui-selected': { color: '#64b5f6' }
            }
          }}
        >
          <Tab 
            label="Trading Dashboard" 
            icon={<TrendingUp />}
            iconPosition="start"
          />
          <Tab 
            label="Quantitative Analysis" 
            icon={<Analytics />}
            iconPosition="start"
          />
          <Tab 
            label="Market Microstructure" 
            icon={<Timeline />}
            iconPosition="start"
          />
          <Tab 
            label="Statistical Arbitrage" 
            icon={<SwapHoriz />}
            iconPosition="start"
          />
        </Tabs>
      </Box>

      {/* Tab Content */}
      {activeTab === 0 && (
        /* Responsive Grid Layout for Trading Dashboard */
        <ResponsiveGridLayout
          className="layout"
          layouts={layouts}
          breakpoints={{ lg: 1200, md: 996, sm: 768, xs: 480, xxs: 0 }}
          cols={{ lg: 12, md: 10, sm: 6, xs: 4, xxs: 2 }}
          rowHeight={30}
          margin={[8, 8]}
          containerPadding={[0, 0]}
          isDraggable={true}
          isResizable={true}
          useCSSTransforms={true}
          draggableHandle=".grid-item-header"
        >
          {/* Main Trading Chart */}
          <div key="chart">
            {renderPanel(
              'chart',
              <TradingChart 
                symbol={selectedSymbol} 
                timeframe={timeframe}
              />,
              `${selectedSymbol} Chart`
            )}
          </div>

          {/* Real-time Prices */}
          <div key="prices">
            {renderPanel(
              'prices',
              <RealTimePrices 
                tickers={tickers} 
                onSymbolSelect={handleSymbolChange}
              />,
              'Market Prices'
            )}
          </div>

          {/* Order Book */}
          <div key="orderbook">
            {renderPanel(
              'orderbook',
              <OrderBook symbol={selectedSymbol} />,
              'Order Book'
            )}
          </div>

          {/* Signal Performance */}
          <div key="performance">
            {renderPanel(
              'performance',
              <SignalPerformance
                symbol={selectedSymbol}
                timeframe={timeframe}
              />,
              '📈 Sinyal Performansı & Geçmiş'
            )}
          </div>

          {/* Trading Panel */}
          <div key="trading">
            {renderPanel(
              'trading',
              <TradingPanel symbol={selectedSymbol} />,
              'Trading Panel'
            )}
          </div>

          {/* Positions */}
          <div key="positions">
            {renderPanel(
              'positions',
              <PositionsPanel />,
              'Positions'
            )}
          </div>
        </ResponsiveGridLayout>
      )}

      {activeTab === 1 && (
        /* Quantitative Analysis Panel */
        <Box sx={{ height: 'calc(100vh - 200px)', overflow: 'auto' }}>
          <QuantitativePanel />
        </Box>
      )}

      {activeTab === 2 && (
        /* Market Microstructure Analysis */
        <Box sx={{ height: 'calc(100vh - 200px)', overflow: 'auto' }}>
          <MarketMicrostructureChart />
        </Box>
      )}

      {activeTab === 3 && (
        /* Statistical Arbitrage & Pairs Trading */
        <Box sx={{ height: 'calc(100vh - 200px)', overflow: 'auto' }}>
          <PairsTradingPanel />
        </Box>
      )}

      {/* Floating Action Button for Quick Access */}
      <Fab
        color="primary"
        sx={{ 
          position: 'fixed', 
          bottom: 16, 
          right: 16,
          background: 'linear-gradient(45deg, #2196F3 30%, #21CBF3 90%)',
          '&:hover': {
            background: 'linear-gradient(45deg, #1976D2 30%, #1E88E5 90%)',
          }
        }}
        onClick={() => setActiveTab((activeTab + 1) % 4)}
      >
        <Analytics />
      </Fab>
    </Box>
  )
}

export default TradingDashboard
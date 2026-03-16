import React from 'react'
import { Routes, Route } from 'react-router-dom'
import { Box, Container } from '@mui/material'
import { motion } from 'framer-motion'

import TradingDashboard from './components/TradingDashboard'
import BacktestPanel from './components/BacktestPanel'
import AnalysisPanel from './components/AnalysisPanel'
import SettingsPanel from './components/SettingsPanel'
import Navbar from './components/Navbar'

function App() {
  return (
    <Box 
      sx={{ 
        height: '100vh', 
        display: 'flex', 
        flexDirection: 'column',
        background: 'linear-gradient(135deg, #0d1421 0%, #1a1f2e 100%)'
      }}
    >
      {/* Navigation Bar */}
      <Navbar />
      
      {/* Main Content */}
      <Box sx={{ flex: 1, overflow: 'hidden' }}>
        <Routes>
          <Route 
            path="/" 
            element={
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                transition={{ duration: 0.5 }}
                style={{ height: '100%' }}
              >
                <TradingDashboard />
              </motion.div>
            } 
          />
          <Route 
            path="/backtest" 
            element={
              <motion.div
                initial={{ opacity: 0, x: 20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ duration: 0.3 }}
              >
                <Container maxWidth="xl" sx={{ py: 2, height: '100%' }}>
                  <BacktestPanel />
                </Container>
              </motion.div>
            } 
          />
          <Route 
            path="/analysis" 
            element={
              <motion.div
                initial={{ opacity: 0, x: 20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ duration: 0.3 }}
              >
                <Container maxWidth="xl" sx={{ py: 2, height: '100%' }}>
                  <AnalysisPanel />
                </Container>
              </motion.div>
            } 
          />
          <Route 
            path="/settings" 
            element={
              <motion.div
                initial={{ opacity: 0, x: 20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ duration: 0.3 }}
              >
                <Container maxWidth="xl" sx={{ py: 2, height: '100%' }}>
                  <SettingsPanel />
                </Container>
              </motion.div>
            } 
          />
        </Routes>
      </Box>
    </Box>
  )
}

export default App
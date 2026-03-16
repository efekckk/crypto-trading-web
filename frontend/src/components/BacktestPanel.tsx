import React from 'react'
import { Box, Typography, Paper } from '@mui/material'

const BacktestPanel: React.FC = () => {
  return (
    <Paper sx={{ p: 3, background: '#1a1f2e', color: '#fff', borderRadius: 2 }}>
      <Typography variant="h5" gutterBottom>Backtest Panel</Typography>
      <Typography color="text.secondary">Backtesting engine coming soon...</Typography>
    </Paper>
  )
}

export default BacktestPanel

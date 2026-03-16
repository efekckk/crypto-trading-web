import React from 'react'
import { Box, Typography } from '@mui/material'

const TradingPanel: React.FC = () => (
  <Box sx={{ p: 2, background: '#1a1f2e', color: '#fff', borderRadius: 1, height: '100%' }}>
    <Typography variant="caption" color="text.secondary">TradingPanel</Typography>
  </Box>
)

export default TradingPanel

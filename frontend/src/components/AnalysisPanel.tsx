import React from 'react'
import { Box, Typography, Paper } from '@mui/material'

const AnalysisPanel: React.FC = () => {
  return (
    <Paper sx={{ p: 3, background: '#1a1f2e', color: '#fff', borderRadius: 2 }}>
      <Typography variant="h5" gutterBottom>Analysis Panel</Typography>
      <Typography color="text.secondary">Advanced market analysis coming soon...</Typography>
    </Paper>
  )
}

export default AnalysisPanel

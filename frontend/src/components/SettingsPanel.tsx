import React from 'react'
import { Box, Typography, Paper } from '@mui/material'

const SettingsPanel: React.FC = () => {
  return (
    <Paper sx={{ p: 3, background: '#1a1f2e', color: '#fff', borderRadius: 2 }}>
      <Typography variant="h5" gutterBottom>Settings</Typography>
      <Typography color="text.secondary">Platform settings coming soon...</Typography>
    </Paper>
  )
}

export default SettingsPanel

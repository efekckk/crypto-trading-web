import React from 'react'
import { AppBar, Toolbar, Typography, Button, Box } from '@mui/material'
import { useNavigate } from 'react-router-dom'
import TrendingUpIcon from '@mui/icons-material/TrendingUp'

const Navbar: React.FC = () => {
  const navigate = useNavigate()

  return (
    <AppBar position="static" sx={{ background: '#0d1421', borderBottom: '1px solid #1e2a3a' }}>
      <Toolbar>
        <TrendingUpIcon sx={{ mr: 1, color: '#00d4ff' }} />
        <Typography variant="h6" sx={{ color: '#00d4ff', fontWeight: 'bold', mr: 3 }}>
          CryptoTrader Pro
        </Typography>
        <Box sx={{ display: 'flex', gap: 1 }}>
          <Button color="inherit" onClick={() => navigate('/')}>Dashboard</Button>
          <Button color="inherit" onClick={() => navigate('/backtest')}>Backtest</Button>
          <Button color="inherit" onClick={() => navigate('/analysis')}>Analysis</Button>
          <Button color="inherit" onClick={() => navigate('/settings')}>Settings</Button>
        </Box>
      </Toolbar>
    </AppBar>
  )
}

export default Navbar

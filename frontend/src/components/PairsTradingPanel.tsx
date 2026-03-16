import React, { useState, useEffect } from 'react';
import {
  Box,
  Card,
  CardContent,
  Typography,
  Grid,
  Chip,
  CircularProgress,
  Alert,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
  SelectChangeEvent,
  Button,
  Paper,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TextField,
  Switch,
  FormControlLabel,
} from '@mui/material';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  AreaChart,
  Area,
  BarChart,
  Bar,
} from 'recharts';
import { 
  TrendingUp, 
  TrendingDown, 
  SwapHoriz, 
  Analytics, 
  CheckCircle,
  Error,
  Warning,
} from '@mui/icons-material';

interface PairSignal {
  signal_type: string;
  confidence: number;
  z_score: number;
  current_spread: number;
  fair_spread: number;
  expected_return: number;
  max_holding_period_minutes: number;
}

interface CointegrationTest {
  symbol_a: string;
  symbol_b: string;
  is_cointegrated: boolean;
  hedge_ratio: number;
  p_value: number;
  adf_statistic: number;
  half_life_days: number;
  hurst_exponent: number;
  interpretation: {
    cointegration_strength: string;
    mean_reversion_speed: string;
    trading_suitability: string;
  };
}

export const PairsTradingPanel: React.FC = () => {
  const [selectedPairs, setSelectedPairs] = useState<string[]>([
    'BTC/USDT_ETH/USDT',
    'ETH/USDT_BNB/USDT',
    'BNB/USDT_ADA/USDT'
  ]);
  const [currentPrices, setCurrentPrices] = useState<{[key: string]: number}>({
    'BTC/USDT': 45000,
    'ETH/USDT': 3000,
    'BNB/USDT': 400,
    'ADA/USDT': 1.2,
    'SOL/USDT': 100,
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string>('');
  const [pairsSignals, setPairsSignals] = useState<{[key: string]: PairSignal}>({});
  const [cointegrationResults, setCointegrationResults] = useState<CointegrationTest[]>([]);
  const [autoRefresh, setAutoRefresh] = useState(false);
  const [spreadData, setSpreadData] = useState<any[]>([]);

  const availableSymbols = ['BTC/USDT', 'ETH/USDT', 'BNB/USDT', 'ADA/USDT', 'SOL/USDT'];
  
  // Generate all possible pairs
  const generatePossiblePairs = () => {
    const pairs = [];
    for (let i = 0; i < availableSymbols.length; i++) {
      for (let j = i + 1; j < availableSymbols.length; j++) {
        pairs.push(`${availableSymbols[i]}_${availableSymbols[j]}`);
      }
    }
    return pairs;
  };

  const possiblePairs = generatePossiblePairs();

  const generatePairsSignals = async () => {
    setLoading(true);
    setError('');
    try {
      const response = await fetch('/api/v1/quant/pairs/signals', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          pairs: selectedPairs,
          prices: currentPrices
        }),
      });
      
      if (!response.ok) throw new Error('Failed to generate pairs signals');
      
      const result = await response.json();
      setPairsSignals(result.data.signals);
      
      // Generate historical spread data for visualization
      generateSpreadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Pairs signal generation failed');
    } finally {
      setLoading(false);
    }
  };

  const testCointegration = async (symbolA: string, symbolB: string) => {
    try {
      const response = await fetch('/api/v1/quant/pairs/cointegration', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          symbol_a: symbolA,
          symbol_b: symbolB,
          lookback_days: 30 
        }),
      });
      
      if (!response.ok) throw new Error(`Failed to test cointegration for ${symbolA}/${symbolB}`);
      
      const result = await response.json();
      return result.data;
    } catch (err) {
      console.error('Cointegration test failed:', err);
      return null;
    }
  };

  const runCointegrationTests = async () => {
    setLoading(true);
    setError('');
    
    const results = [];
    for (const pair of selectedPairs) {
      const [symbolA, symbolB] = pair.split('_');
      const result = await testCointegration(symbolA, symbolB);
      if (result) {
        results.push(result);
      }
    }
    
    setCointegrationResults(results);
    setLoading(false);
  };

  const generateSpreadData = () => {
    // Generate synthetic historical spread data
    const data = [];
    for (let i = 100; i >= 0; i--) {
      const timestamp = new Date(Date.now() - i * 60000); // 1-minute intervals
      
      data.push({
        time: timestamp.toISOString().slice(11, 16),
        'BTC/USDT_ETH/USDT': Math.sin(i / 10) * 0.5 + (Math.random() - 0.5) * 0.2,
        'ETH/USDT_BNB/USDT': Math.cos(i / 8) * 0.3 + (Math.random() - 0.5) * 0.15,
        'BNB/USDT_ADA/USDT': Math.sin(i / 12) * 0.4 + (Math.random() - 0.5) * 0.18,
      });
    }
    setSpreadData(data);
  };

  const getSignalColor = (signal_type: string) => {
    switch (signal_type) {
      case 'long_spread': return '#4caf50';
      case 'short_spread': return '#f44336';
      case 'close_position': return '#ff9800';
      default: return '#9e9e9e';
    }
  };

  const getSignalIcon = (signal_type: string) => {
    switch (signal_type) {
      case 'long_spread': return <TrendingUp color="success" />;
      case 'short_spread': return <TrendingDown color="error" />;
      case 'close_position': return <SwapHoriz color="warning" />;
      default: return <Analytics color="disabled" />;
    }
  };

  const getCointegrationStatusIcon = (isCointegrated: boolean, suitability: string) => {
    if (isCointegrated && suitability === 'High') return <CheckCircle color="success" />;
    if (isCointegrated && suitability === 'Low') return <Warning color="warning" />;
    return <Error color="error" />;
  };

  const formatSignalType = (signal_type: string) => {
    switch (signal_type) {
      case 'long_spread': return 'Long Spread';
      case 'short_spread': return 'Short Spread';
      case 'close_position': return 'Close Position';
      default: return 'No Signal';
    }
  };

  useEffect(() => {
    generatePairsSignals();
  }, []);

  useEffect(() => {
    let interval: NodeJS.Timeout;
    if (autoRefresh) {
      interval = setInterval(() => {
        generatePairsSignals();
      }, 30000); // Refresh every 30 seconds
    }
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [autoRefresh, selectedPairs, currentPrices]);

  return (
    <Box sx={{ width: '100%' }}>
      <Typography variant="h5" sx={{ mb: 3, display: 'flex', alignItems: 'center', gap: 1 }}>
        <SwapHoriz color="primary" />
        Statistical Arbitrage & Pairs Trading
      </Typography>

      {error && (
        <Alert severity="error" sx={{ mb: 2 }} onClose={() => setError('')}>
          {error}
        </Alert>
      )}

      {/* Controls */}
      <Grid container spacing={2} sx={{ mb: 3 }}>
        <Grid item xs={12} md={4}>
          <FormControl fullWidth>
            <InputLabel>Trading Pairs</InputLabel>
            <Select
              multiple
              value={selectedPairs}
              label="Trading Pairs"
              onChange={(e) => setSelectedPairs(typeof e.target.value === 'string' ? e.target.value.split(',') : e.target.value)}
              renderValue={(selected) => (
                <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.5 }}>
                  {selected.map((value) => (
                    <Chip key={value} label={value.replace('_', ' / ')} size="small" />
                  ))}
                </Box>
              )}
            >
              {possiblePairs.map((pair) => (
                <MenuItem key={pair} value={pair}>
                  {pair.replace('_', ' / ')}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        </Grid>
        <Grid item xs={12} md={4}>
          <Box sx={{ display: 'flex', gap: 1, height: '100%', alignItems: 'center' }}>
            <Button
              variant="contained"
              onClick={generatePairsSignals}
              disabled={loading}
              startIcon={loading ? <CircularProgress size={20} /> : <Analytics />}
            >
              Generate Signals
            </Button>
            <Button
              variant="outlined"
              onClick={runCointegrationTests}
              disabled={loading}
            >
              Test Cointegration
            </Button>
          </Box>
        </Grid>
        <Grid item xs={12} md={4}>
          <FormControlLabel
            control={
              <Switch
                checked={autoRefresh}
                onChange={(e) => setAutoRefresh(e.target.checked)}
              />
            }
            label="Auto Refresh (30s)"
          />
        </Grid>
      </Grid>

      {/* Current Prices */}
      <Card sx={{ mb: 3 }}>
        <CardContent>
          <Typography variant="h6" gutterBottom>Current Prices</Typography>
          <Grid container spacing={2}>
            {availableSymbols.map((symbol) => (
              <Grid item xs={6} sm={4} md={2} key={symbol}>
                <TextField
                  fullWidth
                  label={symbol}
                  type="number"
                  value={currentPrices[symbol]}
                  onChange={(e) => setCurrentPrices({
                    ...currentPrices,
                    [symbol]: parseFloat(e.target.value) || 0
                  })}
                  size="small"
                />
              </Grid>
            ))}
          </Grid>
        </CardContent>
      </Card>

      <Grid container spacing={3}>
        {/* Trading Signals */}
        <Grid item xs={12} lg={8}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Active Trading Signals
              </Typography>
              <TableContainer component={Paper} sx={{ maxHeight: 400 }}>
                <Table stickyHeader>
                  <TableHead>
                    <TableRow>
                      <TableCell>Pair</TableCell>
                      <TableCell>Signal</TableCell>
                      <TableCell>Confidence</TableCell>
                      <TableCell>Z-Score</TableCell>
                      <TableCell>Expected Return</TableCell>
                      <TableCell>Max Hold</TableCell>
                      <TableCell>Action</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {Object.entries(pairsSignals).map(([pair, signal]) => (
                      <TableRow key={pair}>
                        <TableCell>
                          <Typography variant="body2" fontWeight="bold">
                            {pair.replace('_', ' / ')}
                          </Typography>
                        </TableCell>
                        <TableCell>
                          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                            {getSignalIcon(signal.signal_type)}
                            <Chip 
                              label={formatSignalType(signal.signal_type)}
                              size="small"
                              style={{ backgroundColor: getSignalColor(signal.signal_type), color: 'white' }}
                            />
                          </Box>
                        </TableCell>
                        <TableCell>
                          <Typography variant="body2" color={signal.confidence > 0.7 ? 'success.main' : 'warning.main'}>
                            {(signal.confidence * 100).toFixed(1)}%
                          </Typography>
                        </TableCell>
                        <TableCell>
                          <Typography variant="body2" color={Math.abs(signal.z_score) > 2 ? 'error.main' : 'text.primary'}>
                            {signal.z_score.toFixed(2)}
                          </Typography>
                        </TableCell>
                        <TableCell>
                          <Typography variant="body2" color={signal.expected_return > 0 ? 'success.main' : 'error.main'}>
                            {(signal.expected_return * 100).toFixed(2)}%
                          </Typography>
                        </TableCell>
                        <TableCell>
                          <Typography variant="body2">
                            {signal.max_holding_period_minutes}min
                          </Typography>
                        </TableCell>
                        <TableCell>
                          <Button size="small" variant="outlined">
                            Execute
                          </Button>
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            </CardContent>
          </Card>
        </Grid>

        {/* Spread Chart */}
        <Grid item xs={12} lg={4}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Historical Spreads
              </Typography>
              <ResponsiveContainer width="100%" height={300}>
                <LineChart data={spreadData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="time" />
                  <YAxis />
                  <Tooltip />
                  <Legend />
                  {selectedPairs.map((pair, index) => (
                    <Line 
                      key={pair}
                      type="monotone" 
                      dataKey={pair} 
                      stroke={['#8884d8', '#82ca9d', '#ffc658'][index % 3]}
                      strokeWidth={2}
                      name={pair.replace('_', '/')}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>
        </Grid>

        {/* Cointegration Results */}
        {cointegrationResults.length > 0 && (
          <Grid item xs={12}>
            <Card>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  Cointegration Test Results
                </Typography>
                <TableContainer component={Paper}>
                  <Table>
                    <TableHead>
                      <TableRow>
                        <TableCell>Pair</TableCell>
                        <TableCell>Status</TableCell>
                        <TableCell>Hedge Ratio</TableCell>
                        <TableCell>P-Value</TableCell>
                        <TableCell>Half-Life</TableCell>
                        <TableCell>Hurst Exponent</TableCell>
                        <TableCell>Trading Suitability</TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {cointegrationResults.map((result, index) => (
                        <TableRow key={index}>
                          <TableCell>
                            <Typography variant="body2" fontWeight="bold">
                              {result.symbol_a} / {result.symbol_b}
                            </Typography>
                          </TableCell>
                          <TableCell>
                            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                              {getCointegrationStatusIcon(result.is_cointegrated, result.interpretation.trading_suitability)}
                              <Chip 
                                label={result.is_cointegrated ? 'Cointegrated' : 'Not Cointegrated'}
                                color={result.is_cointegrated ? 'success' : 'error'}
                                size="small"
                              />
                            </Box>
                          </TableCell>
                          <TableCell>{result.hedge_ratio.toFixed(4)}</TableCell>
                          <TableCell>
                            <Typography variant="body2" color={result.p_value < 0.05 ? 'success.main' : 'error.main'}>
                              {result.p_value.toFixed(4)}
                            </Typography>
                          </TableCell>
                          <TableCell>{result.half_life_days.toFixed(1)} days</TableCell>
                          <TableCell>{result.hurst_exponent.toFixed(3)}</TableCell>
                          <TableCell>
                            <Chip 
                              label={result.interpretation.trading_suitability}
                              color={result.interpretation.trading_suitability === 'High' ? 'success' : 'warning'}
                              size="small"
                            />
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </TableContainer>
              </CardContent>
            </Card>
          </Grid>
        )}
      </Grid>
    </Box>
  );
};

export default PairsTradingPanel;
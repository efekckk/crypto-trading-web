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
} from '@mui/material';
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  BarChart,
  Bar,
  ScatterChart,
  Scatter,
  Cell,
  PieChart,
  Pie,
} from 'recharts';
import { TrendingUp, TrendingDown, Timeline, Analytics } from '@mui/icons-material';

interface OrderBookLevel {
  price: number;
  size: number;
  cumulative: number;
}

interface MicrostructureMetrics {
  order_flow_imbalance: number;
  static_order_book_imbalance: number;
  micro_price: number;
  vamp: number;
  liquidity_ratio: number;
  price_impact: number;
  effective_spread: number;
}

interface OrderBookData {
  bids: OrderBookLevel[];
  asks: OrderBookLevel[];
  mid_price: number;
  spread: number;
  total_bid_volume: number;
  total_ask_volume: number;
}

export const MarketMicrostructureChart: React.FC = () => {
  const [symbol, setSymbol] = useState('BTC/USDT');
  const [depth, setDepth] = useState(20);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string>('');
  const [orderBookData, setOrderBookData] = useState<OrderBookData | null>(null);
  const [metrics, setMetrics] = useState<MicrostructureMetrics | null>(null);
  const [historicalOFI, setHistoricalOFI] = useState<any[]>([]);

  const symbols = ['BTC/USDT', 'ETH/USDT', 'BNB/USDT', 'ADA/USDT', 'SOL/USDT'];
  const depths = [10, 20, 30, 50];

  const analyzeMarketMicrostructure = async () => {
    setLoading(true);
    setError('');
    try {
      const response = await fetch('/api/v1/quant/orderflow/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ symbol, depth }),
      });
      
      if (!response.ok) throw new Error('Failed to analyze market microstructure');
      
      const result = await response.json();
      setOrderBookData(result.data.orderbook_metrics);
      setMetrics(result.data.flow_metrics);
      
      // Generate historical OFI data for visualization
      generateHistoricalOFI();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analysis failed');
    } finally {
      setLoading(false);
    }
  };

  const generateHistoricalOFI = () => {
    // Generate synthetic historical OFI data for demo
    const historicalData = [];
    const now = new Date();
    
    for (let i = 100; i >= 0; i--) {
      const timestamp = new Date(now.getTime() - i * 60000); // 1-minute intervals
      const ofi = Math.sin(i / 10) * 0.5 + (Math.random() - 0.5) * 0.3;
      const price = 45000 + Math.sin(i / 20) * 2000 + (Math.random() - 0.5) * 500;
      
      historicalData.push({
        time: timestamp.toISOString().slice(11, 16), // HH:MM format
        ofi: ofi.toFixed(3),
        price: price.toFixed(2),
        volume_imbalance: (Math.random() - 0.5) * 0.4,
        liquidity_ratio: 0.6 + Math.random() * 0.3,
      });
    }
    
    setHistoricalOFI(historicalData);
  };

  const getOFIColor = (ofi: number) => {
    if (ofi > 0.1) return '#4caf50'; // Strong buying pressure - green
    if (ofi < -0.1) return '#f44336'; // Strong selling pressure - red
    return '#ff9800'; // Neutral - orange
  };

  const getMetricInterpretation = (metric: string, value: number) => {
    switch (metric) {
      case 'ofi':
        if (value > 0.1) return { status: 'Strong Buy Pressure', color: 'success' };
        if (value < -0.1) return { status: 'Strong Sell Pressure', color: 'error' };
        return { status: 'Balanced Flow', color: 'warning' };
      case 'vamp':
        if (value > 0.001) return { status: 'High Volatility', color: 'warning' };
        return { status: 'Low Volatility', color: 'success' };
      case 'liquidity_ratio':
        if (value > 0.7) return { status: 'High Liquidity', color: 'success' };
        if (value < 0.3) return { status: 'Low Liquidity', color: 'error' };
        return { status: 'Moderate Liquidity', color: 'info' };
      case 'price_impact':
        if (value > 0.001) return { status: 'High Impact', color: 'error' };
        return { status: 'Low Impact', color: 'success' };
      default:
        return { status: 'Normal', color: 'info' };
    }
  };

  useEffect(() => {
    analyzeMarketMicrostructure();
  }, []);

  return (
    <Box sx={{ width: '100%' }}>
      <Typography variant="h5" sx={{ mb: 3, display: 'flex', alignItems: 'center', gap: 1 }}>
        <Timeline color="primary" />
        Market Microstructure Analysis
      </Typography>

      {error && (
        <Alert severity="error" sx={{ mb: 2 }} onClose={() => setError('')}>
          {error}
        </Alert>
      )}

      {/* Controls */}
      <Grid container spacing={2} sx={{ mb: 3 }}>
        <Grid item xs={12} sm={4}>
          <FormControl fullWidth>
            <InputLabel>Symbol</InputLabel>
            <Select
              value={symbol}
              label="Symbol"
              onChange={(e: SelectChangeEvent) => setSymbol(e.target.value)}
            >
              {symbols.map(sym => (
                <MenuItem key={sym} value={sym}>{sym}</MenuItem>
              ))}
            </Select>
          </FormControl>
        </Grid>
        <Grid item xs={12} sm={4}>
          <FormControl fullWidth>
            <InputLabel>Order Book Depth</InputLabel>
            <Select
              value={depth}
              label="Order Book Depth"
              onChange={(e: SelectChangeEvent) => setDepth(Number(e.target.value))}
            >
              {depths.map(d => (
                <MenuItem key={d} value={d}>{d} levels</MenuItem>
              ))}
            </Select>
          </FormControl>
        </Grid>
        <Grid item xs={12} sm={4}>
          <Button
            variant="contained"
            onClick={analyzeMarketMicrostructure}
            disabled={loading}
            fullWidth
            startIcon={loading ? <CircularProgress size={20} /> : <Analytics />}
          >
            Analyze
          </Button>
        </Grid>
      </Grid>

      {/* Key Metrics Cards */}
      {metrics && (
        <Grid container spacing={2} sx={{ mb: 3 }}>
          <Grid item xs={6} md={3}>
            <Card>
              <CardContent sx={{ textAlign: 'center' }}>
                <Typography variant="h4" color="primary" gutterBottom>
                  {metrics.order_flow_imbalance.toFixed(3)}
                </Typography>
                <Typography variant="subtitle2" gutterBottom>
                  Order Flow Imbalance
                </Typography>
                <Chip 
                  label={getMetricInterpretation('ofi', metrics.order_flow_imbalance).status}
                  color={getMetricInterpretation('ofi', metrics.order_flow_imbalance).color as any}
                  size="small"
                />
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={6} md={3}>
            <Card>
              <CardContent sx={{ textAlign: 'center' }}>
                <Typography variant="h4" color="secondary" gutterBottom>
                  ${metrics.micro_price.toFixed(2)}
                </Typography>
                <Typography variant="subtitle2" gutterBottom>
                  Micro Price
                </Typography>
                <Typography variant="caption" color="text.secondary">
                  Volume-weighted mid
                </Typography>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={6} md={3}>
            <Card>
              <CardContent sx={{ textAlign: 'center' }}>
                <Typography variant="h4" color="info.main" gutterBottom>
                  {(metrics.liquidity_ratio * 100).toFixed(1)}%
                </Typography>
                <Typography variant="subtitle2" gutterBottom>
                  Liquidity Ratio
                </Typography>
                <Chip 
                  label={getMetricInterpretation('liquidity_ratio', metrics.liquidity_ratio).status}
                  color={getMetricInterpretation('liquidity_ratio', metrics.liquidity_ratio).color as any}
                  size="small"
                />
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={6} md={3}>
            <Card>
              <CardContent sx={{ textAlign: 'center' }}>
                <Typography variant="h4" color="warning.main" gutterBottom>
                  {(metrics.effective_spread * 10000).toFixed(1)}
                </Typography>
                <Typography variant="subtitle2" gutterBottom>
                  Effective Spread (bps)
                </Typography>
                <Typography variant="caption" color="text.secondary">
                  Transaction cost
                </Typography>
              </CardContent>
            </Card>
          </Grid>
        </Grid>
      )}

      {/* Charts */}
      <Grid container spacing={3}>
        {/* Historical OFI Chart */}
        <Grid item xs={12} lg={8}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Order Flow Imbalance Timeline
              </Typography>
              <ResponsiveContainer width="100%" height={300}>
                <AreaChart data={historicalOFI}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="time" />
                  <YAxis />
                  <Tooltip 
                    labelFormatter={(label) => `Time: ${label}`}
                    formatter={(value: any, name: string) => [
                      typeof value === 'number' ? value.toFixed(3) : value,
                      name === 'ofi' ? 'Order Flow Imbalance' : 
                      name === 'volume_imbalance' ? 'Volume Imbalance' : name
                    ]}
                  />
                  <Legend />
                  <Area 
                    type="monotone" 
                    dataKey="ofi" 
                    stroke="#8884d8" 
                    fill="#8884d8"
                    fillOpacity={0.3}
                    name="OFI"
                  />
                  <Area 
                    type="monotone" 
                    dataKey="volume_imbalance" 
                    stroke="#82ca9d" 
                    fill="#82ca9d"
                    fillOpacity={0.3}
                    name="Volume Imbalance"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>
        </Grid>

        {/* Liquidity Distribution */}
        <Grid item xs={12} lg={4}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Liquidity Distribution
              </Typography>
              <ResponsiveContainer width="100%" height={300}>
                <PieChart>
                  <Pie
                    data={[
                      { name: 'Bid Liquidity', value: orderBookData?.total_bid_volume || 100, fill: '#4caf50' },
                      { name: 'Ask Liquidity', value: orderBookData?.total_ask_volume || 80, fill: '#f44336' },
                    ]}
                    cx="50%"
                    cy="50%"
                    outerRadius={80}
                    dataKey="value"
                    label={(entry) => `${entry.name}: ${entry.value.toFixed(1)}`}
                  />
                  <Tooltip />
                </PieChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>
        </Grid>

        {/* Detailed Metrics Table */}
        <Grid item xs={12}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>
                Detailed Microstructure Metrics
              </Typography>
              {metrics && (
                <TableContainer component={Paper}>
                  <Table>
                    <TableHead>
                      <TableRow>
                        <TableCell>Metric</TableCell>
                        <TableCell>Value</TableCell>
                        <TableCell>Status</TableCell>
                        <TableCell>Description</TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      <TableRow>
                        <TableCell>Order Flow Imbalance (OFI)</TableCell>
                        <TableCell>{metrics.order_flow_imbalance.toFixed(4)}</TableCell>
                        <TableCell>
                          <Chip 
                            label={getMetricInterpretation('ofi', metrics.order_flow_imbalance).status}
                            color={getMetricInterpretation('ofi', metrics.order_flow_imbalance).color as any}
                            size="small"
                          />
                        </TableCell>
                        <TableCell>Measures buying vs selling pressure in order book</TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell>VAMP</TableCell>
                        <TableCell>{metrics.vamp.toFixed(6)}</TableCell>
                        <TableCell>
                          <Chip 
                            label={getMetricInterpretation('vamp', metrics.vamp).status}
                            color={getMetricInterpretation('vamp', metrics.vamp).color as any}
                            size="small"
                          />
                        </TableCell>
                        <TableCell>Volume-weighted Average Micro Price</TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell>Price Impact</TableCell>
                        <TableCell>{(metrics.price_impact * 10000).toFixed(2)} bps</TableCell>
                        <TableCell>
                          <Chip 
                            label={getMetricInterpretation('price_impact', metrics.price_impact).status}
                            color={getMetricInterpretation('price_impact', metrics.price_impact).color as any}
                            size="small"
                          />
                        </TableCell>
                        <TableCell>Expected price movement from market orders</TableCell>
                      </TableRow>
                      <TableRow>
                        <TableCell>Static OBI</TableCell>
                        <TableCell>{metrics.static_order_book_imbalance.toFixed(4)}</TableCell>
                        <TableCell>
                          <Chip label="Normal" color="info" size="small" />
                        </TableCell>
                        <TableCell>Static order book imbalance ratio</TableCell>
                      </TableRow>
                    </TableBody>
                  </Table>
                </TableContainer>
              )}
            </CardContent>
          </Card>
        </Grid>
      </Grid>
    </Box>
  );
};

export default MarketMicrostructureChart;
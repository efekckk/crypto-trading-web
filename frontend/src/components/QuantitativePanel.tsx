import React, { useState, useEffect } from 'react';
import {
  Box,
  Grid,
  Card,
  CardContent,
  Typography,
  Tabs,
  Tab,
  Button,
  TextField,
  CircularProgress,
  Alert,
  Chip,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Paper,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
  SelectChangeEvent,
} from '@mui/material';
import {
  TrendingUp,
  Analytics,
  AutoGraph,
  Psychology,
  AccountBalance,
} from '@mui/icons-material';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, BarChart, Bar } from 'recharts';

interface TabPanelProps {
  children?: React.ReactNode;
  index: number;
  value: number;
}

function TabPanel(props: TabPanelProps) {
  const { children, value, index, ...other } = props;
  return (
    <div
      role="tabpanel"
      hidden={value !== index}
      id={`quant-tabpanel-${index}`}
      aria-labelledby={`quant-tab-${index}`}
      {...other}
    >
      {value === index && <Box sx={{ p: 3 }}>{children}</Box>}
    </div>
  );
}

interface OrderFlowMetrics {
  order_flow_imbalance: number;
  static_order_book_imbalance: number;
  micro_price: number;
  vamp: number;
  liquidity_ratio: number;
  price_impact: number;
  effective_spread: number;
}

interface CointegrationResult {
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

interface TransformerPrediction {
  period: number;
  predicted_price: number;
  change_percent: number;
  confidence_lower: number;
  confidence_upper: number;
}

export const QuantitativePanel: React.FC = () => {
  const [activeTab, setActiveTab] = useState(0);
  const [symbol, setSymbol] = useState('BTC/USDT');
  const [loading, setLoading] = useState(false);
  const [orderFlowData, setOrderFlowData] = useState<OrderFlowMetrics | null>(null);
  const [cointegrationData, setCointegrationData] = useState<CointegrationResult | null>(null);
  const [transformerPredictions, setTransformerPredictions] = useState<TransformerPrediction[]>([]);
  const [signalData, setSignalData] = useState<any>(null);
  const [error, setError] = useState<string>('');

  const handleTabChange = (event: React.SyntheticEvent, newValue: number) => {
    setActiveTab(newValue);
  };

  const analyzeOrderFlow = async () => {
    setLoading(true);
    setError('');
    try {
      const response = await fetch('/api/v1/quant/orderflow/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ symbol, depth: 20 }),
      });
      
      if (!response.ok) throw new Error('Failed to analyze order flow');
      
      const result = await response.json();
      setOrderFlowData(result.data.flow_metrics);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Order flow analysis failed');
    } finally {
      setLoading(false);
    }
  };

  const testCointegration = async () => {
    setLoading(true);
    setError('');
    try {
      const response = await fetch('/api/v1/quant/pairs/cointegration', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          symbol_a: 'BTC/USDT', 
          symbol_b: 'ETH/USDT',
          lookback_days: 30 
        }),
      });
      
      if (!response.ok) throw new Error('Failed to test cointegration');
      
      const result = await response.json();
      setCointegrationData(result.data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Cointegration test failed');
    } finally {
      setLoading(false);
    }
  };

  const generateTransformerPredictions = async () => {
    setLoading(true);
    setError('');
    try {
      const response = await fetch('/api/v1/quant/transformer/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          symbol,
          prediction_horizon: 10,
          use_ensemble: true 
        }),
      });
      
      if (!response.ok) throw new Error('Failed to generate predictions');
      
      const result = await response.json();
      setTransformerPredictions(result.data.predictions);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction generation failed');
    } finally {
      setLoading(false);
    }
  };

  const processSignal = async () => {
    setLoading(true);
    setError('');
    try {
      const response = await fetch('/api/v1/quant/signal/process', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          symbol,
          method: 'wavelet',
          timeframes: ['1min', '5min', '15min', '1h']
        }),
      });
      
      if (!response.ok) throw new Error('Failed to process signal');
      
      const result = await response.json();
      setSignalData(result.data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Signal processing failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <Box sx={{ width: '100%' }}>
      <Typography variant="h4" sx={{ mb: 3, display: 'flex', alignItems: 'center', gap: 2 }}>
        <Analytics color="primary" />
        Quantitative Analysis Hub
      </Typography>

      {error && (
        <Alert severity="error" sx={{ mb: 2 }} onClose={() => setError('')}>
          {error}
        </Alert>
      )}

      <Box sx={{ borderBottom: 1, borderColor: 'divider', mb: 3 }}>
        <Tabs value={activeTab} onChange={handleTabChange} aria-label="quantitative analysis tabs">
          <Tab 
            icon={<TrendingUp />} 
            label="Order Flow" 
            id="quant-tab-0"
            aria-controls="quant-tabpanel-0"
          />
          <Tab 
            icon={<AutoGraph />} 
            label="Statistical Arbitrage" 
            id="quant-tab-1"
            aria-controls="quant-tabpanel-1"
          />
          <Tab 
            icon={<Psychology />} 
            label="ML Predictions" 
            id="quant-tab-2"
            aria-controls="quant-tabpanel-2"
          />
          <Tab 
            icon={<Analytics />} 
            label="Signal Processing" 
            id="quant-tab-3"
            aria-controls="quant-tabpanel-3"
          />
          <Tab 
            icon={<AccountBalance />} 
            label="Market Making" 
            id="quant-tab-4"
            aria-controls="quant-tabpanel-4"
          />
        </Tabs>
      </Box>

      {/* Order Flow Analysis */}
      <TabPanel value={activeTab} index={0}>
        <Grid container spacing={3}>
          <Grid item xs={12} md={4}>
            <Card>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  Order Flow Configuration
                </Typography>
                <FormControl fullWidth sx={{ mb: 2 }}>
                  <InputLabel>Symbol</InputLabel>
                  <Select
                    value={symbol}
                    label="Symbol"
                    onChange={(e: SelectChangeEvent) => setSymbol(e.target.value)}
                  >
                    <MenuItem value="BTC/USDT">BTC/USDT</MenuItem>
                    <MenuItem value="ETH/USDT">ETH/USDT</MenuItem>
                    <MenuItem value="BNB/USDT">BNB/USDT</MenuItem>
                  </Select>
                </FormControl>
                <Button 
                  variant="contained" 
                  onClick={analyzeOrderFlow}
                  disabled={loading}
                  fullWidth
                  startIcon={loading ? <CircularProgress size={20} /> : <TrendingUp />}
                >
                  Analyze Order Flow
                </Button>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={12} md={8}>
            {orderFlowData && (
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom>
                    Order Flow Imbalance Metrics
                  </Typography>
                  <Grid container spacing={2}>
                    <Grid item xs={6} sm={3}>
                      <Box textAlign="center">
                        <Typography variant="h4" color="primary">
                          {orderFlowData.order_flow_imbalance.toFixed(3)}
                        </Typography>
                        <Typography variant="caption">OFI</Typography>
                      </Box>
                    </Grid>
                    <Grid item xs={6} sm={3}>
                      <Box textAlign="center">
                        <Typography variant="h4" color="secondary">
                          {orderFlowData.micro_price.toFixed(2)}
                        </Typography>
                        <Typography variant="caption">Micro Price</Typography>
                      </Box>
                    </Grid>
                    <Grid item xs={6} sm={3}>
                      <Box textAlign="center">
                        <Typography variant="h4" color="info.main">
                          {orderFlowData.vamp.toFixed(4)}
                        </Typography>
                        <Typography variant="caption">VAMP</Typography>
                      </Box>
                    </Grid>
                    <Grid item xs={6} sm={3}>
                      <Box textAlign="center">
                        <Typography variant="h4" color="success.main">
                          {(orderFlowData.liquidity_ratio * 100).toFixed(1)}%
                        </Typography>
                        <Typography variant="caption">Liquidity Ratio</Typography>
                      </Box>
                    </Grid>
                  </Grid>
                </CardContent>
              </Card>
            )}
          </Grid>
        </Grid>
      </TabPanel>

      {/* Statistical Arbitrage */}
      <TabPanel value={activeTab} index={1}>
        <Grid container spacing={3}>
          <Grid item xs={12} md={4}>
            <Card>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  Cointegration Testing
                </Typography>
                <Button 
                  variant="contained" 
                  onClick={testCointegration}
                  disabled={loading}
                  fullWidth
                  startIcon={loading ? <CircularProgress size={20} /> : <AutoGraph />}
                >
                  Test BTC/ETH Cointegration
                </Button>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={12} md={8}>
            {cointegrationData && (
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom>
                    Cointegration Results: {cointegrationData.symbol_a} vs {cointegrationData.symbol_b}
                  </Typography>
                  
                  <Grid container spacing={2} sx={{ mb: 2 }}>
                    <Grid item xs={12} sm={4}>
                      <Chip 
                        label={cointegrationData.is_cointegrated ? "Cointegrated" : "Not Cointegrated"}
                        color={cointegrationData.is_cointegrated ? "success" : "error"}
                        variant="outlined"
                      />
                    </Grid>
                    <Grid item xs={12} sm={4}>
                      <Chip 
                        label={`${cointegrationData.interpretation.cointegration_strength} Strength`}
                        color="info"
                        variant="outlined"
                      />
                    </Grid>
                    <Grid item xs={12} sm={4}>
                      <Chip 
                        label={`${cointegrationData.interpretation.trading_suitability} Suitability`}
                        color={cointegrationData.interpretation.trading_suitability === 'High' ? 'success' : 'warning'}
                        variant="outlined"
                      />
                    </Grid>
                  </Grid>

                  <TableContainer component={Paper}>
                    <Table size="small">
                      <TableHead>
                        <TableRow>
                          <TableCell>Metric</TableCell>
                          <TableCell>Value</TableCell>
                          <TableCell>Interpretation</TableCell>
                        </TableRow>
                      </TableHead>
                      <TableBody>
                        <TableRow>
                          <TableCell>Hedge Ratio</TableCell>
                          <TableCell>{cointegrationData.hedge_ratio}</TableCell>
                          <TableCell>Optimal hedge amount</TableCell>
                        </TableRow>
                        <TableRow>
                          <TableCell>P-Value</TableCell>
                          <TableCell>{cointegrationData.p_value}</TableCell>
                          <TableCell>{cointegrationData.interpretation.cointegration_strength}</TableCell>
                        </TableRow>
                        <TableRow>
                          <TableCell>Half-Life</TableCell>
                          <TableCell>{cointegrationData.half_life_days} days</TableCell>
                          <TableCell>{cointegrationData.interpretation.mean_reversion_speed} reversion</TableCell>
                        </TableRow>
                        <TableRow>
                          <TableCell>Hurst Exponent</TableCell>
                          <TableCell>{cointegrationData.hurst_exponent}</TableCell>
                          <TableCell>{cointegrationData.hurst_exponent < 0.5 ? 'Mean reverting' : 'Trending'}</TableCell>
                        </TableRow>
                      </TableBody>
                    </Table>
                  </TableContainer>
                </CardContent>
              </Card>
            )}
          </Grid>
        </Grid>
      </TabPanel>

      {/* Transformer Predictions */}
      <TabPanel value={activeTab} index={2}>
        <Grid container spacing={3}>
          <Grid item xs={12} md={4}>
            <Card>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  ML Prediction Settings
                </Typography>
                <FormControl fullWidth sx={{ mb: 2 }}>
                  <InputLabel>Symbol</InputLabel>
                  <Select
                    value={symbol}
                    label="Symbol"
                    onChange={(e: SelectChangeEvent) => setSymbol(e.target.value)}
                  >
                    <MenuItem value="BTC/USDT">BTC/USDT</MenuItem>
                    <MenuItem value="ETH/USDT">ETH/USDT</MenuItem>
                    <MenuItem value="BNB/USDT">BNB/USDT</MenuItem>
                  </Select>
                </FormControl>
                <Button 
                  variant="contained" 
                  onClick={generateTransformerPredictions}
                  disabled={loading}
                  fullWidth
                  startIcon={loading ? <CircularProgress size={20} /> : <Psychology />}
                >
                  Generate Predictions
                </Button>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={12} md={8}>
            {transformerPredictions.length > 0 && (
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom>
                    Transformer Price Predictions
                  </Typography>
                  <ResponsiveContainer width="100%" height={300}>
                    <LineChart data={transformerPredictions}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="period" />
                      <YAxis />
                      <Tooltip />
                      <Legend />
                      <Line 
                        type="monotone" 
                        dataKey="predicted_price" 
                        stroke="#8884d8" 
                        name="Predicted Price"
                      />
                      <Line 
                        type="monotone" 
                        dataKey="confidence_upper" 
                        stroke="#82ca9d" 
                        strokeDasharray="5 5"
                        name="Upper Confidence"
                      />
                      <Line 
                        type="monotone" 
                        dataKey="confidence_lower" 
                        stroke="#ffc658" 
                        strokeDasharray="5 5"
                        name="Lower Confidence"
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            )}
          </Grid>
        </Grid>
      </TabPanel>

      {/* Signal Processing */}
      <TabPanel value={activeTab} index={3}>
        <Grid container spacing={3}>
          <Grid item xs={12} md={4}>
            <Card>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  Signal Processing
                </Typography>
                <FormControl fullWidth sx={{ mb: 2 }}>
                  <InputLabel>Symbol</InputLabel>
                  <Select
                    value={symbol}
                    label="Symbol"
                    onChange={(e: SelectChangeEvent) => setSymbol(e.target.value)}
                  >
                    <MenuItem value="BTC/USDT">BTC/USDT</MenuItem>
                    <MenuItem value="ETH/USDT">ETH/USDT</MenuItem>
                    <MenuItem value="BNB/USDT">BNB/USDT</MenuItem>
                  </Select>
                </FormControl>
                <Button 
                  variant="contained" 
                  onClick={processSignal}
                  disabled={loading}
                  fullWidth
                  startIcon={loading ? <CircularProgress size={20} /> : <Analytics />}
                >
                  Process Signal
                </Button>
              </CardContent>
            </Card>
          </Grid>

          <Grid item xs={12} md={8}>
            {signalData && (
              <Card>
                <CardContent>
                  <Typography variant="h6" gutterBottom>
                    Signal Quality Metrics
                  </Typography>
                  <Grid container spacing={2}>
                    <Grid item xs={6} sm={3}>
                      <Box textAlign="center">
                        <Typography variant="h4" color="primary">
                          {(signalData.signal_metrics.signal_strength * 100).toFixed(1)}%
                        </Typography>
                        <Typography variant="caption">Signal Strength</Typography>
                      </Box>
                    </Grid>
                    <Grid item xs={6} sm={3}>
                      <Box textAlign="center">
                        <Typography variant="h4" color="secondary">
                          {signalData.signal_metrics.snr_db.toFixed(1)} dB
                        </Typography>
                        <Typography variant="caption">SNR</Typography>
                      </Box>
                    </Grid>
                    <Grid item xs={6} sm={3}>
                      <Box textAlign="center">
                        <Typography variant="h4" color="info.main">
                          {(signalData.signal_metrics.trend_strength * 100).toFixed(1)}%
                        </Typography>
                        <Typography variant="caption">Trend Strength</Typography>
                      </Box>
                    </Grid>
                    <Grid item xs={6} sm={3}>
                      <Box textAlign="center">
                        <Typography variant="h4" color="success.main">
                          {signalData.sample_data.improvement_pct}%
                        </Typography>
                        <Typography variant="caption">Improvement</Typography>
                      </Box>
                    </Grid>
                  </Grid>
                </CardContent>
              </Card>
            )}
          </Grid>
        </Grid>
      </TabPanel>

      {/* Market Making */}
      <TabPanel value={activeTab} index={4}>
        <Grid container spacing={3}>
          <Grid item xs={12}>
            <Card>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  Market Making Optimization
                </Typography>
                <Typography variant="body2" color="text.secondary">
                  Advanced market making algorithms using the Avellaneda-Stoikov model for optimal bid/ask spread pricing.
                </Typography>
                <Button 
                  variant="outlined" 
                  sx={{ mt: 2 }}
                  startIcon={<AccountBalance />}
                >
                  Configure Market Making Parameters
                </Button>
              </CardContent>
            </Card>
          </Grid>
        </Grid>
      </TabPanel>
    </Box>
  );
};

export default QuantitativePanel;
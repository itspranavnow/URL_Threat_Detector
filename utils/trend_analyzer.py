import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from prophet import Prophet
import plotly.graph_objects as go
from datetime import datetime, timedelta

class TrendAnalyzer:
    """Utility class for analyzing and forecasting URL threat trends."""
    
    def __init__(self):
        self.model = None
        self.forecast_data = None
    
    def prepare_data_for_prophet(self, df: pd.DataFrame, 
                                date_column: str = 'date',
                                threat_column: str = 'label') -> pd.DataFrame:
        """Prepare data for Prophet forecasting."""
        # Ensure date column is datetime
        df[date_column] = pd.to_datetime(df[date_column])
        
        # Group by date and calculate threat percentage
        daily_threats = df.groupby(date_column)[threat_column].agg(['count', 'sum'])
        daily_threats['threat_percentage'] = (daily_threats['sum'] / daily_threats['count']) * 100
        
        # Prepare for Prophet (requires 'ds' and 'y' columns)
        prophet_data = daily_threats.reset_index()
        prophet_data = prophet_data.rename(columns={
            date_column: 'ds',
            'threat_percentage': 'y'
        })
        
        return prophet_data[['ds', 'y']]
    
    def train_prophet_model(self, data: pd.DataFrame, 
                           periods: int = 30,
                           seasonality_mode: str = 'multiplicative') -> Dict:
        """Train Prophet model for threat trend forecasting."""
        try:
            # Initialize Prophet model
            self.model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=False,
                seasonality_mode=seasonality_mode,
                changepoint_prior_scale=0.05
            )
            
            # Fit the model
            self.model.fit(data)
            
            # Make future predictions
            future = self.model.make_future_dataframe(periods=periods)
            forecast = self.model.predict(future)
            
            self.forecast_data = forecast
            
            # Calculate model performance metrics
            performance = self._calculate_performance_metrics(data, forecast)
            
            return {
                'status': 'success',
                'forecast': forecast,
                'performance': performance,
                'model': self.model
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def _calculate_performance_metrics(self, actual: pd.DataFrame, 
                                     forecast: pd.DataFrame) -> Dict:
        """Calculate performance metrics for the model."""
        # Merge actual and forecast data
        merged = actual.merge(forecast[['ds', 'yhat']], on='ds', how='inner')
        
        # Calculate metrics
        mae = np.mean(np.abs(merged['y'] - merged['yhat']))
        mse = np.mean((merged['y'] - merged['yhat']) ** 2)
        rmse = np.sqrt(mse)
        
        # Calculate R-squared
        ss_res = np.sum((merged['y'] - merged['yhat']) ** 2)
        ss_tot = np.sum((merged['y'] - merged['y'].mean()) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        return {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r_squared': r_squared
        }
    
    def get_forecast_summary(self) -> Dict:
        """Get summary of forecast results."""
        if self.forecast_data is None:
            return {'error': 'No forecast data available'}
        
        # Get recent and future predictions
        recent = self.forecast_data.tail(30)  # Last 30 days
        future = self.forecast_data.tail(7)   # Next 7 days
        
        return {
            'recent_avg_threat': recent['yhat'].mean(),
            'future_avg_threat': future['yhat'].mean(),
            'trend_direction': 'increasing' if future['yhat'].iloc[-1] > recent['yhat'].iloc[0] else 'decreasing',
            'trend_magnitude': abs(future['yhat'].iloc[-1] - recent['yhat'].iloc[0]),
            'confidence_interval': {
                'lower': future['yhat_lower'].mean(),
                'upper': future['yhat_upper'].mean()
            }
        }
    
    def create_trend_plot(self, actual_data: Optional[pd.DataFrame] = None) -> go.Figure:
        """Create interactive plot of threat trends."""
        if self.forecast_data is None:
            return go.Figure()
        
        fig = go.Figure()
        
        # Add forecast line
        fig.add_trace(go.Scatter(
            x=self.forecast_data['ds'],
            y=self.forecast_data['yhat'],
            mode='lines',
            name='Forecast',
            line=dict(color='blue', width=2)
        ))
        
        # Add confidence interval
        fig.add_trace(go.Scatter(
            x=self.forecast_data['ds'].tolist() + self.forecast_data['ds'].tolist()[::-1],
            y=self.forecast_data['yhat_upper'].tolist() + self.forecast_data['yhat_lower'].tolist()[::-1],
            fill='toself',
            fillcolor='rgba(0,100,255,0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name='Confidence Interval'
        ))
        
        # Add actual data if provided
        if actual_data is not None:
            fig.add_trace(go.Scatter(
                x=actual_data['ds'],
                y=actual_data['y'],
                mode='markers',
                name='Actual',
                marker=dict(color='red', size=6)
            ))
        
        fig.update_layout(
            title='URL Threat Trend Forecast',
            xaxis_title='Date',
            yaxis_title='Threat Percentage (%)',
            hovermode='x unified'
        )
        
        return fig
    
    def generate_insights(self) -> List[str]:
        """Generate insights from the trend analysis."""
        if self.forecast_data is None:
            return ["No forecast data available for insights"]
        
        insights = []
        summary = self.get_forecast_summary()
        
        # Trend direction insight
        if summary['trend_direction'] == 'increasing':
            insights.append("⚠️ Threat levels are predicted to increase in the coming days")
        else:
            insights.append("✅ Threat levels are predicted to decrease in the coming days")
        
        # Magnitude insight
        if summary['trend_magnitude'] > 5:
            insights.append(f"📈 Significant change expected: {summary['trend_magnitude']:.1f}% change")
        elif summary['trend_magnitude'] > 2:
            insights.append(f"📊 Moderate change expected: {summary['trend_magnitude']:.1f}% change")
        else:
            insights.append("📉 Minimal change expected in threat levels")
        
        # Confidence interval insight
        ci_width = summary['confidence_interval']['upper'] - summary['confidence_interval']['lower']
        if ci_width > 10:
            insights.append("🔍 High uncertainty in predictions - consider more data")
        else:
            insights.append("🎯 Predictions show good confidence levels")
        
        return insights

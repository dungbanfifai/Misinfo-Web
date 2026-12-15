import { Bar } from 'react-chartjs-2';
import './ChartSetup.js';
import { DATASET_NAMES } from '../theme.js';

export default function ModelPerformanceChart({ metrics }) {
  if (!metrics?.by_dataset) return null;

  const metricKey = metrics.metric?.toLowerCase().includes('f1') ? 'macro_f1' : 'accuracy';
  const metricLabel = metricKey === 'macro_f1' ? 'macro-F1' : 'accuracy';
  const entries = Object.entries(metrics.by_dataset);
  const data = {
    labels: entries.map(([dataset]) => DATASET_NAMES[dataset] || dataset),
    datasets: [{
      label: metricLabel,
      data: entries.map(([, result]) => Number((result[metricKey] * 100).toFixed(1))),
      backgroundColor: '#5474c8',
      borderRadius: 5,
      barThickness: 18,
    }],
  };
  const options = {
    indexAxis: 'y',
    scales: {
      x: {
        min: 0,
        max: 100,
        title: { display: true, text: `${metricLabel} on held-out test data (%)` },
      },
      y: { grid: { display: false } },
    },
    plugins: {
      legend: { display: false },
      tooltip: { callbacks: { label: (item) => ` ${item.raw}% ${metricLabel}` } },
    },
  };

  return (
    <figure className="chart-box" aria-label={`Model ${metricLabel} on held-out test datasets`}>
      <figcaption>Trained model · held-out test {metricLabel} by dataset</figcaption>
      <Bar data={data} options={options} height={Math.max(120, entries.length * 38)} />
    </figure>
  );
}

import { Bar } from 'react-chartjs-2';
import './ChartSetup.js';
import { VERDICTS } from '../theme.js';

// Horizontal bars: per-claim "risk of being false" (0-100), coloured by status.
export default function ClaimsChart({ claims }) {
  const data = {
    labels: claims.map((c, i) => `Claim ${i + 1}`),
    datasets: [
      {
        data: claims.map((c) => Math.round(c.score * 100)),
        backgroundColor: claims.map((c) => VERDICTS[c.status].color),
        borderRadius: 4,
        barThickness: 18,
      },
    ],
  };

  const options = {
    indexAxis: 'y',
    scales: {
      x: { min: 0, max: 100, title: { display: true, text: 'Probability classified misleading (%)' } },
      y: { grid: { display: false } },
    },
    plugins: {
      legend: { display: false },
      tooltip: {
        callbacks: {
          title: (items) => claims[items[0].dataIndex].text.slice(0, 80),
          label: (c) => ` ${c.raw}% misleading probability (${VERDICTS[claims[c.dataIndex].status].label})`,
        },
      },
    },
  };

  return (
    <figure className="chart-box" aria-label="Per-claim misleading probabilities">
      <figcaption>Model score for analysed text</figcaption>
      <Bar data={data} options={options} height={Math.max(90, claims.length * 38)} />
    </figure>
  );
}

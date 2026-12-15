import {
  Chart as ChartJS,
  ArcElement,
  BarElement,
  CategoryScale,
  LinearScale,
  RadialLinearScale,
  PointElement,
  LineElement,
  Filler,
  Tooltip,
  Legend,
} from 'chart.js';

ChartJS.register(
  ArcElement, BarElement, CategoryScale, LinearScale, RadialLinearScale, PointElement, LineElement, Filler, Tooltip, Legend,
);

// Pick up text colour from CSS so charts follow light/dark mode.
const css = getComputedStyle(document.documentElement);
ChartJS.defaults.color = css.getPropertyValue('--muted').trim() || '#666';
ChartJS.defaults.font.family = 'inherit';

export default ChartJS;

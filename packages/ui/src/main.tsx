import { render } from 'solid-js/web';
import './styles/app.css';
import { App } from './App';
import type { TabgridRuntimeWindow } from './utils/reload_control';

export function mountTabGridApp(): () => void {
  const win = window as TabgridRuntimeWindow;
  win.__TABGRID_APP_DISPOSE__?.();
  win.__TABGRID_APP_DISPOSE__ = undefined;

  const root = document.getElementById('root');
  if (!root) {
    throw new Error('Root element #root not found in index.html');
  }

  root.textContent = '';
  const dispose = render(() => <App />, root);
  const wrappedDispose = () => {
    if (win.__TABGRID_APP_DISPOSE__ === wrappedDispose) {
      win.__TABGRID_APP_DISPOSE__ = undefined;
    }
    dispose();
  };
  win.__TABGRID_APP_DISPOSE__ = wrappedDispose;
  return wrappedDispose;
}

mountTabGridApp();

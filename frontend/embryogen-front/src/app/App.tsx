import { RouterProvider } from 'react-router';
import { router } from './routes';
import { EmbryoProvider } from './context/EmbryoContext';

export default function App() {
  return (
    <EmbryoProvider>
      <RouterProvider router={router} />
    </EmbryoProvider>
  );
}

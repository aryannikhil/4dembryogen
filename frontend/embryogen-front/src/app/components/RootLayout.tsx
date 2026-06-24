import { Outlet, Link, useLocation } from "react-router";
import { Upload } from "lucide-react";
import { useState } from "react";
import { UploadModal } from "./UploadModal";
import { Button } from "./ui/button";

export function RootLayout() {
  const location = useLocation();
  const [showUploadModal, setShowUploadModal] = useState(false);

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Clinical header */}
      <header className="bg-white text-slate-800 border-b border-slate-200 shadow-sm">
        <div className="container mx-auto px-6 py-3">
          <div className="flex items-center justify-between">
            <Link to="/" className="flex items-center gap-2">
              <img src="/src/assets/logo.svg" alt="EmbryoGen Logo" className="h-9 w-auto" />
            </Link>

            <nav className="flex items-center gap-6 text-sm">
              <Link
                to="/"
                className={`px-3 py-1.5 rounded font-medium transition-colors ${location.pathname === '/' ? 'bg-slate-100 text-slate-900' : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'}`}
              >
                Cohort View
              </Link>
              <Link
                to="/compare"
                className={`px-3 py-1.5 rounded font-medium transition-colors ${location.pathname === '/compare' ? 'bg-slate-100 text-slate-900' : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'}`}
              >
                Compare Embryos
              </Link>
              <Button
                onClick={() => setShowUploadModal(true)}
                variant="outline"
                size="sm"
                className="border-slate-300 text-slate-700 hover:bg-slate-100"
              >
                <Upload className="w-4 h-4 mr-2" />
                Upload Data
              </Button>
            </nav>
          </div>
        </div>
      </header>

      {/* Main content */}
      <main>
        <Outlet />
      </main>

      {/* Upload modal */}
      <UploadModal open={showUploadModal} onClose={() => setShowUploadModal(false)} />
    </div>
  );
}
import React, { createContext, useContext, useState, useEffect } from 'react';
import { Embryo } from '../types';
import { mockCohortData } from '../data/mockData';

interface EmbryoContextType {
  embryos: Embryo[];
  addEmbryo: (embryo: Embryo) => void;
  deleteEmbryo: (id: string) => void;
  getEmbryoById: (id: string) => Embryo | undefined;
}

const EmbryoContext = createContext<EmbryoContextType | undefined>(undefined);

export function EmbryoProvider({ children }: { children: React.ReactNode }) {
  const [embryos, setEmbryos] = useState<Embryo[]>([]);

  useEffect(() => {
    const saved = localStorage.getItem('embryogen_analyzed_embryos');
    const parsedSaved = saved ? JSON.parse(saved) : [];
    
    // Merge mock data with saved data, prioritizing saved data for clashing IDs
    const initialEmbryos = [...mockCohortData.embryos];
    parsedSaved.forEach((savedEmbryo: Embryo) => {
      const idx = initialEmbryos.findIndex(e => e.id === savedEmbryo.id);
      if (idx !== -1) {
        initialEmbryos[idx] = savedEmbryo;
      } else {
        initialEmbryos.push(savedEmbryo);
      }
    });
    setEmbryos(initialEmbryos);
  }, []);

  const addEmbryo = (embryo: Embryo) => {
    setEmbryos(prev => {
      // Replace any existing embryo with the same ID (prevents duplicates)
      const filtered = prev.filter(e => e.id !== embryo.id);
      const updated = [...filtered, embryo];
      
      // Persist embryos that are either brand new or have replaced a mock embryo
      const userEmbryos = updated.filter(e => {
        const mock = mockCohortData.embryos.find(m => m.id === e.id);
        if (!mock) return true;
        return e.totalFrames !== mock.totalFrames || e.observationDurationHours !== mock.observationDurationHours;
      });
      
      localStorage.setItem('embryogen_analyzed_embryos', JSON.stringify(userEmbryos));
      return updated;
    });
  };

  const deleteEmbryo = (id: string) => {
    setEmbryos(prev => {
      const target = prev.find(e => e.id === id);
      if (target) {
        // ── Memory Cleanup: Revoke all frame-associated Object URLs ────────
        target.frames.forEach(frame => {
          if (frame.planePaths) {
            Object.values(frame.planePaths).forEach(url => {
              if (url.startsWith('blob:')) {
                URL.revokeObjectURL(url);
              }
            });
          }
        });
      }

      const updated = prev.filter(e => e.id !== id);
      const userEmbryos = updated.filter(e => {
        const mock = mockCohortData.embryos.find(m => m.id === e.id);
        if (!mock) return true;
        return e.totalFrames !== mock.totalFrames || e.observationDurationHours !== mock.observationDurationHours;
      });
      localStorage.setItem('embryogen_analyzed_embryos', JSON.stringify(userEmbryos));
      return updated;
    });
  };

  const getEmbryoById = (id: string) => {
    return embryos.find(e => e.id === id);
  };

  return (
    <EmbryoContext.Provider value={{ embryos, addEmbryo, deleteEmbryo, getEmbryoById }}>
      {children}
    </EmbryoContext.Provider>
  );
}

export function useEmbryos() {
  const context = useContext(EmbryoContext);
  if (context === undefined) {
    throw new Error('useEmbryos must be used within an EmbryoProvider');
  }
  return context;
}

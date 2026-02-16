import { useState } from 'react'

function App() {
  const [file, setFile] = useState<File | null>(null)
  const [status, setStatus] = useState<string>('Ready')
  const [resultImage, setResultImage] = useState<string | null>(null)

  const handleUpload = async () => {
    if (!file) return;
    setStatus('Processing...');
    setResultImage(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch('http://localhost:8000/enhance', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) throw new Error('Backend error');

      const blob = await response.blob();
      const imageUrl = URL.createObjectURL(blob);
      
      setResultImage(imageUrl);
      setStatus('Success! Image Enhanced.');
    } catch (error) {
      console.error(error);
      setStatus('Error connecting to backend');
    }
  }

  // --- NEW DOWNLOAD FUNCTION ---
  const downloadImage = () => {
    if (!resultImage) return;
    const link = document.createElement('a');
    link.href = resultImage;
    link.download = `enhanced_${file?.name || 'photo.jpg'}`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  }

  return (
    <div style={{ padding: '40px', fontFamily: 'sans-serif', maxWidth: '600px', margin: '0 auto' }}>
      <h1>PhotoPerfect</h1>
      <p>Status: <strong>{status}</strong></p>
      
      <div style={{ marginBottom: '20px', display: 'flex', gap: '10px' }}>
        <input 
          type="file" 
          accept="image/jpeg, image/png"
          onChange={(e) => setFile(e.target.files?.[0] || null)} 
        />
        <button 
            onClick={handleUpload} 
            disabled={!file || status === 'Processing...'}
            style={{ padding: '8px 16px', cursor: 'pointer' }}
        >
          Enhance
        </button>
      </div>

      {resultImage && (
        <div style={{ borderTop: '1px solid #ccc', paddingTop: '20px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
            <h3>Result:</h3>
            <button 
                onClick={downloadImage}
                style={{ padding: '8px 16px', backgroundColor: '#007bff', color: 'white', border: 'none', borderRadius: '4px', cursor: 'pointer' }}
            >
              Download 4K Photo
            </button>
          </div>
          <img 
            src={resultImage} 
            alt="Enhanced" 
            style={{ width: '100%', borderRadius: '8px', boxShadow: '0 4px 12px rgba(0,0,0,0.15)' }} 
          />
        </div>
      )}
    </div>
  )
}

export default App
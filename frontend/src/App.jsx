import { useMemo, useState } from 'react'

const PIPELINES = [
  { value: 'rag_fusion', label: 'RAG Fusion' },
  { value: 'hyde', label: 'HyDE' },
  { value: 'crag', label: 'CRAG' },
  { value: 'graph_rag', label: 'Graph RAG' },
]

// Sample queries drawn from CRAG dataset domains: finance, music, movies, sports, open
const SAMPLE_QUERIES = [
  { label: 'Movies – Visual Effects Oscar 2021', query: 'Which movie won the oscar best visual effects in 2021?' },
  { label: 'Movies – Physics Device Film', query: 'What is a movie to feature a person who can create and control a device that can manipulate the laws of physics?' },
  { label: 'Sports – Steve Nash 3PT Attempts', query: 'How many 3-point attempts did Steve Nash average per game in seasons he made the 50-40-90 club?' },
  { label: 'Finance – Salesforce CEO Background', query: 'Where did the CEO of Salesforce previously work?' },
  { label: 'Finance – Dow Jones Best Performer', query: 'What company in the Dow Jones is the best performer today?' },
  { label: 'Music – Animated Film Oscar 2004', query: 'In 2004, which animated film was recognized with the best animated feature film award?' },
  { label: 'Open – Southern Africa Countries', query: 'What are the countries that are located in southern Africa?' },
  { label: 'Finance – Pixar Avg Gross', query: 'What is the average gross for the top 3 Pixar movies?' },
  { label: 'Open – Who directed Inception?', query: 'Who directed Inception?' },
  { label: 'Sports – Federer vs Nadal Grand Slams', query: 'Which athlete has won more Grand Slams, Federer or Nadal?' },
]

export default function App() {
  const [query, setQuery] = useState(SAMPLE_QUERIES[0].query)
  const [pipeline, setPipeline] = useState('rag_fusion')
  const [topK, setTopK] = useState(3)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)

  const canRun = useMemo(() => query.trim().length > 0 && !loading, [query, loading])

  const runQuery = async () => {
    setLoading(true)
    setError('')
    setResult(null)
    try {
      const response = await fetch('/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, pipeline, top_k: topK }),
      })
      const data = await response.json()
      if (!response.ok) {
        throw new Error(data?.error || 'Request failed')
      }
      setResult(data)
    } catch (e) {
      setError(e.message || 'Unexpected error')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div style={{ maxWidth: 980, margin: '32px auto', fontFamily: 'Inter, system-ui, sans-serif' }}>
      <h1 style={{ marginBottom: 8 }}>RAG in the Wild</h1>
      <p style={{ color: '#555', marginTop: 0 }}>Run and compare RAG Fusion, HyDE, CRAG, and Graph RAG.</p>

      <div style={{ display: 'grid', gap: 12, marginTop: 16 }}>
        <label>
          <div style={{ marginBottom: 6, fontWeight: 600 }}>Query</div>
          <textarea
            rows={3}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Ask a factual question..."
            style={{ width: '100%', padding: 10, borderRadius: 8, border: '1px solid #ddd' }}
          />
        </label>

        <div>
          <div style={{ marginBottom: 6, fontWeight: 600, fontSize: 13 }}>Sample queries from dataset:</div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {SAMPLE_QUERIES.map((s) => (
              <button
                key={s.query}
                onClick={() => setQuery(s.query)}
                style={{
                  padding: '4px 10px',
                  borderRadius: 20,
                  border: '1px solid #d1d5db',
                  background: query === s.query ? '#2563eb' : '#f9fafb',
                  color: query === s.query ? '#fff' : '#374151',
                  fontSize: 12,
                  cursor: 'pointer',
                }}
              >
                {s.label}
              </button>
            ))}
          </div>
        </div>

        <div style={{ display: 'flex', gap: 12, alignItems: 'end', flexWrap: 'wrap' }}>
          <label>
            <div style={{ marginBottom: 6, fontWeight: 600 }}>Pipeline</div>
            <select
              value={pipeline}
              onChange={(e) => setPipeline(e.target.value)}
              style={{ padding: '8px 10px', borderRadius: 8, border: '1px solid #ddd' }}
            >
              {PIPELINES.map((p) => (
                <option key={p.value} value={p.value}>
                  {p.label}
                </option>
              ))}
            </select>
          </label>

          <label>
            <div style={{ marginBottom: 6, fontWeight: 600 }}>Top-K</div>
            <input
              type="number"
              min={1}
              max={10}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value || 3))}
              style={{ width: 90, padding: '8px 10px', borderRadius: 8, border: '1px solid #ddd' }}
            />
          </label>

          <button
            onClick={runQuery}
            disabled={!canRun}
            style={{
              padding: '10px 16px',
              borderRadius: 8,
              border: 'none',
              background: canRun ? '#2563eb' : '#9ca3af',
              color: '#fff',
              cursor: canRun ? 'pointer' : 'not-allowed',
            }}
          >
            {loading ? 'Running...' : 'Run'}
          </button>
        </div>
      </div>

      {error && (
        <div style={{ marginTop: 18, padding: 12, borderRadius: 8, background: '#fee2e2', color: '#991b1b' }}>
          {error}
        </div>
      )}

      {result && (
        <div style={{ marginTop: 24, display: 'grid', gap: 16 }}>
          <section style={{ padding: 14, border: '1px solid #e5e7eb', borderRadius: 10 }}>
            <h3 style={{ marginTop: 0 }}>Generated Answer</h3>
            <p style={{ whiteSpace: 'pre-wrap', marginBottom: 0 }}>{result.answer}</p>
          </section>

          <section style={{ padding: 14, border: '1px solid #e5e7eb', borderRadius: 10 }}>
            <h3 style={{ marginTop: 0 }}>Retrieved Chunks</h3>
            {(result.retrieved || []).length === 0 && <p>No chunks retrieved.</p>}
            {(result.retrieved || []).map((item, idx) => (
              <article
                key={`${item.chunk_id}-${idx}`}
                style={{ padding: 12, border: '1px solid #f1f5f9', borderRadius: 8, marginBottom: 10 }}
              >
                <div style={{ fontSize: 13, color: '#374151', marginBottom: 8 }}>
                  <strong>#{idx + 1}</strong> · score: {(item.score ?? 0).toFixed(4)}
                </div>
                <div style={{ fontSize: 13, color: '#6b7280', marginBottom: 8 }}>
                  source: {item?.meta?.page_name || item?.meta?.page_url || `chunk-${item.chunk_id}`}
                </div>
                <div style={{ whiteSpace: 'pre-wrap', lineHeight: 1.4 }}>{item.text}</div>
              </article>
            ))}
          </section>
        </div>
      )}
    </div>
  )
}

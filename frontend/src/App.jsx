
import { useState, useRef } from 'react'
import { sendMessage } from './services/chatApi'
import './App.css'
import { uploadPdf } from './services/uploadApi'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

function App() {
  // Store chat messages
  const [messages, setMessages] = useState([])

  // Store text typed by the user
  const [inputText, setInputText] = useState('')

  // Store selected PDF files
  const [selectedFiles, setSelectedFiles] = useState([])

  // Track whether the backend is responding
  const [isLoading, setIsLoading] = useState(false)

  // Reference to the hidden PDF input
  const fileInputRef = useRef(null)

  // Used to ignore responses from an older chat
  const chatVersionRef = useRef(0)

  // Handle PDF selection
  
  // Handle PDF selection and upload
  
async function handleFileSelect(event) {
  // Get selected files
  const files = Array.from(event.target.files || [])

  // Accept PDF files only
  const pdfFiles = files.filter((file) =>
    file.name.toLowerCase().endsWith('.pdf')
  )

  // Store successfully uploaded files
  const uploadedFiles = []

  // Upload each PDF
  for (const file of pdfFiles) {
    try {
      const result = await uploadPdf(file)

      console.log('PDF uploaded:', result)

      // Store file details and page count
      uploadedFiles.push({
        name: file.name,
        size: file.size,
        pages: result.page_count,
        file_id: result.file_id
      })

    } catch (error) {
      console.error('PDF upload failed:', error)
      alert(`Failed to upload ${file.name}`)
    }
  }

  // Add successfully uploaded files without duplicates
  setSelectedFiles((previousFiles) => {
    const newFiles = uploadedFiles.filter(
      (newFile) =>
        !previousFiles.some(
          (oldFile) =>
            oldFile.name === newFile.name &&
            oldFile.size === newFile.size
        )
    )

    return [...previousFiles, ...newFiles]
  })

  // Reset file input
  event.target.value = ''
}


  // Remove a selected PDF
  function handleRemoveFile(indexToRemove) {
    setSelectedFiles((previousFiles) =>
      previousFiles.filter(
        (_, index) => index !== indexToRemove
      )
    )
  }

  // Start a new chat
  function handleNewChat() {
    chatVersionRef.current += 1

    setMessages([])
    setInputText('')
    setSelectedFiles([])
    setIsLoading(false)
  }

  // Send a message to FastAPI
  async function handleSendMessage(event) {
    event.preventDefault()

    const message = inputText.trim()

    // Do not send empty messages
    if (!message || isLoading) return

    const currentChatVersion = chatVersionRef.current

    // Add user's message to the screen
    setMessages((previousMessages) => [
      ...previousMessages,
      {
        id: crypto.randomUUID(),
        role: 'user',
        text: message
      }
    ])

    // Clear the input box
    setInputText('')
    setIsLoading(true)

    try {
      // Call our backend through chatApi.js
  const data = await sendMessage(
  message,
  selectedFiles[0]?.file_id,
  messages.slice(-10).map(({ role, text }) => ({
    role,
    content: text
  }))
)

      // Ignore response if New Chat was clicked
      if (currentChatVersion !== chatVersionRef.current) {
        return
      }

      // Extract the reply from FastAPI
      const reply =
        typeof data === 'string'
          ? data
          : data.reply

      // Add assistant reply to the chat
      setMessages((previousMessages) => [
        ...previousMessages,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          text: reply || 'No response received.'
        }
      ])
    } catch (error) {
      if (currentChatVersion !== chatVersionRef.current) {
        return
      }

      console.error('Chat API error:', error)

      // Show error in the chat
      setMessages((previousMessages) => [
        ...previousMessages,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          text:
            'Unable to connect to the backend. Please try again.'
        }
      ])
    } finally {
      if (currentChatVersion === chatVersionRef.current) {
        setIsLoading(false)
      }
    }
  }

  return (
    <div className="app">

      {/* LEFT SIDEBAR */}
      <aside className="sidebar">

        <h2 className="logo">📄 PDF AI</h2>

        <button
          className="new-chat"
          type="button"
          onClick={handleNewChat}
        >
          + New Chat
        </button>

        <div className="history">
          <p>Chat History</p>

          <button
            className="history-item"
            type="button"
          >
            My first chat
          </button>
        </div>

        <div className="account">
          My Account
        </div>

      </aside>

      {/* MAIN CHAT SECTION */}
      <main className="chat-container">

        {/* Hidden PDF file input */}
        <input
          type="file"
          accept=".pdf,application/pdf"
          multiple
          ref={fileInputRef}
          onChange={handleFileSelect}
          hidden
        />

        {/* Header */}
        <header className="chat-header">
          <h3>AI PDF Chatbot</h3>
        </header>

        
{/* Selected PDF list */}
{selectedFiles.length > 0 && (
  <div className="selected-files">
    <p>Selected PDFs:</p>

    {selectedFiles.map((file, index) => (
      <div
        key={`${file.name}-${file.size}-${index}`}
        className="file-item"
      >
        <span>
          📄 {file.name} — Pages: {file.pages ?? 'N/A'}
        </span>

        <button
          type="button"
          className="remove-file"
          onClick={() => handleRemoveFile(index)}
          aria-label={`Remove ${file.name}`}
        >
          ×
        </button>
      </div>
    ))}
  </div>
)}


        {/* CHAT AREA */}
        <section className="chat-area">

          {messages.length === 0 ? (

            <div className="welcome">

              <div className="pdf-icon">📄</div>

              <h1>Chat with your PDFs</h1>

              <p>
                Upload your documents and ask
                anything about them.
              </p>

              <button
                className="upload-button"
                type="button"
                onClick={() =>
                  fileInputRef.current?.click()
                }
              >
                + Upload PDFs
              </button>

            </div>

          ) : (

            <div className="messages">

              {messages.map((message) => (

                <div
                  key={message.id}
                  className={
                    message.role === 'assistant'
                      ? 'assistant-message'
                      : 'user-message'
                  }
                >
                 <ReactMarkdown remarkPlugins={[remarkGfm]}>
                  {message.text}
                 </ReactMarkdown>
                </div>

              ))}

              {isLoading && (
                <div
                  className="assistant-message"
                  role="status"
                >
                  Thinking...
                </div>
              )}

            </div>

          )}

        </section>

        {/* MESSAGE INPUT */}
        <form
          className="message-box"
          onSubmit={handleSendMessage}
        >

          <input
            type="text"
            placeholder="Ask anything about your PDFs..."
            value={inputText}
            onChange={(event) =>
              setInputText(event.target.value)
            }
          />

          <button
            type="submit"
            disabled={isLoading}
          >
            ↑
          </button>

        </form>

      </main>

    </div>
  )
}

export default App

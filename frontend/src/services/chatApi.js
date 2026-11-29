
export async function sendMessage(message) {
  // Send the user's message to our FastAPI backend.
  const response = await fetch('http://127.0.0.1:8000/api/chat', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({
      message: message
    })
  })

  // Check whether the request succeeded.
  if (!response.ok) {
    throw new Error(`HTTP error: ${response.status}`)
  }

  // Convert the backend's JSON response to JavaScript data.
  return await response.json()
}

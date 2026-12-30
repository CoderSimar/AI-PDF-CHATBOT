export async function sendMessage(message, fileId, history = []){
  const response = await fetch('http://127.0.0.1:8000/api/chat', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({
      message: message,
      file_id: fileId,
      history: history
      
    })
  })

  if (!response.ok) {
    throw new Error('Failed to send message')
  }

  return await response.json()
}
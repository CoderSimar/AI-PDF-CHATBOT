
export async function uploadPdf(file) {
  // This function uploads a PDF to our FastAPI backend.

  const formData = new FormData()
  // Creates a container for sending files to the server.

  formData.append('file', file)
  // Adds the selected PDF to the form data.
  // 'file' must match the parameter name in FastAPI.

  const response = await fetch('http://127.0.0.1:8000/api/upload', {
    method: 'POST',
    body: formData
  })
  // Sends the PDF to our backend using HTTP POST.

  if (!response.ok) {
  const errorData = await response.json()
  throw new Error(errorData.detail || `Upload failed: ${response.status}`)
}
  // Checks whether the server accepted the upload.

  const data = await response.json()
  // Converts the JSON response into a JavaScript object.

  return data
  // Returns the upload result to our React component.
}

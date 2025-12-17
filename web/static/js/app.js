document.addEventListener('DOMContentLoaded', function() {
    // DOM elements
    const messageInput = document.getElementById('messageInput');
    const sendButton = document.getElementById('sendButton');
    const clearButton = document.getElementById('clearButton');
    const chatMessages = document.getElementById('chatMessages');
    const statusDot = document.getElementById('statusDot');
    const statusText = document.getElementById('statusText');
    const temperature = document.getElementById('temperature');
    const temperatureValue = document.getElementById('temperatureValue');
    const maxLength = document.getElementById('maxLength');
    const topK = document.getElementById('topK');
    const topP = document.getElementById('topP');
    
    // Update temperature value display
    temperature.addEventListener('input', function() {
        temperatureValue.textContent = this.value;
    });
    
    // Check model status on page load
    checkModelStatus();
    
    // Event listeners
    sendButton.addEventListener('click', sendMessage);
    clearButton.addEventListener('click', clearChat);
    messageInput.addEventListener('keydown', function(e) {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });
    
    // Check model status
    async function checkModelStatus() {
        try {
            const response = await fetch('/api/status');
            const data = await response.json();
            
            if (data.model_loaded) {
                statusDot.classList.add('online');
                statusText.textContent = `模型已加载 (运行在: ${data.device})`;
            } else {
                statusDot.classList.add('offline');
                statusText.textContent = '模型未加载';
            }
        } catch (error) {
            statusDot.classList.add('offline');
            statusText.textContent = '无法连接到服务器';
            console.error('Error checking model status:', error);
        }
    }
    
    // Send message function
    async function sendMessage() {
        const message = messageInput.value.trim();
        if (!message) return;
        
        // Disable input and button during processing
        messageInput.disabled = true;
        sendButton.disabled = true;
        
        // Add user message to chat
        addMessage('user', message);
        messageInput.value = '';
        
        // Show typing indicator
        const typingId = showTypingIndicator();
        
        try {
            // Get generation parameters
            const params = {
                prompt: message,
                temperature: parseFloat(temperature.value),
                max_length: parseInt(maxLength.value),
                do_sample: true,
                repetition_penalty: 1.0
            };
            
            // Add top_k if specified
            if (topK.value && parseInt(topK.value) > 0) {
                params.top_k = parseInt(topK.value);
            }
            
            // Add top_p if specified
            if (topP.value && parseFloat(topP.value) > 0) {
                params.top_p = parseFloat(topP.value);
            }
            
            // Send request to server
            const response = await fetch('/api/generate', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(params)
            });
            
            const data = await response.json();
            
            // Remove typing indicator
            removeTypingIndicator(typingId);
            
            if (response.ok) {
                // Add assistant response to chat
                addMessage('assistant', data.generated_text);
            } else {
                // Show error message
                addMessage('system', `错误: ${data.error}`);
            }
        } catch (error) {
            // Remove typing indicator
            removeTypingIndicator(typingId);
            
            // Show error message
            addMessage('system', `网络错误: ${error.message}`);
            console.error('Error generating response:', error);
        } finally {
            // Re-enable input and button
            messageInput.disabled = false;
            sendButton.disabled = false;
            messageInput.focus();
        }
    }
    
    // Add message to chat
    function addMessage(sender, content) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}`;
        
        const messageContent = document.createElement('div');
        messageContent.className = 'message-content';
        
        const paragraph = document.createElement('p');
        paragraph.textContent = content;
        
        messageContent.appendChild(paragraph);
        messageDiv.appendChild(messageContent);
        
        chatMessages.appendChild(messageDiv);
        
        // Scroll to bottom
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }
    
    // Show typing indicator
    function showTypingIndicator() {
        const typingId = 'typing-' + Date.now();
        const messageDiv = document.createElement('div');
        messageDiv.className = 'message assistant';
        messageDiv.id = typingId;
        
        const messageContent = document.createElement('div');
        messageContent.className = 'message-content';
        
        const typingIndicator = document.createElement('div');
        typingIndicator.className = 'typing-indicator';
        
        for (let i = 0; i < 3; i++) {
            const dot = document.createElement('span');
            typingIndicator.appendChild(dot);
        }
        
        messageContent.appendChild(typingIndicator);
        messageDiv.appendChild(messageContent);
        
        chatMessages.appendChild(messageDiv);
        
        // Scroll to bottom
        chatMessages.scrollTop = chatMessages.scrollHeight;
        
        return typingId;
    }
    
    // Remove typing indicator
    function removeTypingIndicator(typingId) {
        const typingElement = document.getElementById(typingId);
        if (typingElement) {
            typingElement.remove();
        }
    }
    
    // Clear chat function
    function clearChat() {
        // Remove all messages except the first system message
        while (chatMessages.children.length > 1) {
            chatMessages.removeChild(chatMessages.lastChild);
        }
        
        // Add system message
        addMessage('system', '对话已清空。请输入您的新问题或提示。');
    }
});
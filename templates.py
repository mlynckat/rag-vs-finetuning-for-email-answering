#!/usr/bin/env python3
"""
Comprehensive templates file for email generation.
Contains all prompt templates for different combinations of:
- use_german_prompt (True/False)
- use_fewshot (True/False) 
- model_name (openai/opensource)
"""

from langchain import PromptTemplate, FewShotPromptTemplate


def get_templates(use_german_prompt=False, use_fewshot=False, model_name="opensource"):
    """
    Get email generation templates based on configuration.
    
    Args:
        use_german_prompt (bool): Whether to use German prompts
        use_fewshot (bool): Whether to use few-shot prompting
        model_name (str): Model type ("openai" or "opensource")
    
    Returns:
        tuple: (query_template, answer_template) or FewShotPromptTemplate for few-shot
    """
    
    # Few-shot examples (same for all configurations)
    examples = [
        {"question": "Was bedeutet Basiskonto und wie funktioniert es?",
         "email": "Betreff: Frage zum Basiskonto \n\nSehr geehrte Damen und Herren,\nkönnten Sie mir bitte helfen? Ich habe gehört, dass es ein sogenanntes Basiskonto gibt und würde gerne mehr darüber erfahren.\nKönnen Sie mir bitte erklären, was ein Basiskonto ist und wie es funktioniert? \nIch bedanke mich im Voraus für Ihre Hilfe und freue mich auf Ihre Rückmeldung.\nMit freundlichen Grüßen \n[customer_name]"},
        {"question": "Ich kann mein Wearable nicht aktivieren. Was nun?",
         "email": "Betreff: Verknüpfung meiner Debitkarte mit meinem Wearable \n\nSehr geehrte Damen und Herren,\n\nmein Name ist [customer_name] und ich bin Kunde bei der Bank. Ich habe kürzlich ein Wearable erworben und möchte gerne meine Debitkarte damit verknüpfen. Leider bin ich mir nicht ganz sicher, wie ich das bewerkstelligen soll und hoffe, dass Sie mir weiterhelfen können.\n\nIch habe bereits versucht, online Informationen zu diesem Thema zu finden, allerdings ohne Erfolg. Daher wende ich mich nun direkt an Sie. Könnten Sie mir bitte erklären, wie ich meine Debitkarte mit meinem Wearable verknüpfen kann? Welche Schritte muss ich dafür unternehmen und gibt es besondere Voraussetzungen, die ich beachten muss?\n\nEs wäre für mich sehr hilfreich, wenn Sie mir diese Fragen beantworten könnten, da ich das Wearable gerne zeitnah verwenden würde. Ich bedanke mich bereits im Voraus für Ihre Unterstützung und freue mich auf Ihre Antwort.\n\nMit freundlichen Grüßen\n[customer_name]"},
        {"question": "Was kostet GeoControl?",
         "email": "Betreff: Frage zu GeoControl \n\nSehr geehrte Damen und Herren,\n\n Ich hätte eine kurze Frage zu GeoControl. Könnten Sie mir bitte mitteilen, was die Kosten dafür sind?\n\nVielen Dank im Voraus für Ihre Hilfe.\n\nMit freundlichen Grüßen,\n[customer_name]"},
    ]
    
    # If few-shot is requested, return FewShotPromptTemplate
    if use_fewshot:
        example_template = """
        User: {question}
        AI: {email}
        """
        
        example_prompt = PromptTemplate(
            input_variables=["question", "email"],
            template=example_template
        )
        
        if use_german_prompt:
            prefix = """Der User bittet AI, eine E-Mail in seinem Namen auf Deutsch an eine Bank zu schreiben, die auf einer von ihm gestellten Frage (question) basiert.
            """
        else:
            prefix = """User is asking AI to write an email in German from his or her name to a bank based on a question he or she has.
        """
        
        suffix = """
        User: {question}
        AI: """
        
        return FewShotPromptTemplate(
            examples=examples,
            example_prompt=example_prompt,
            prefix=prefix,
            suffix=suffix,
            input_variables=["question"],
            example_separator="\n\n"
        )
    
    # Regular templates based on configuration
    if model_name == "openai":
        if use_german_prompt:
            # OpenAI + German prompt
            query_template = """
Du bist Kunde einer Bank. Dein Name ist {customer_name}. Du hast folgende Frage: {question}.
Schreibe eine vollständige E-Mail, in der du deine Frage stellst. Erstelle auch eine Betreffzeile für deine E-Mail. Richte dich an unbekannte Empfänger deiner E-Mail. Bedanke dich für ihre Hilfe und unterschreibe mit deinem Namen.
Gestalte deine E-Mail eher {length}.
Die E-Mail sollte auf Deutsch verfasst sein.
"""
            
            answer_template = """
Du bist Mitarbeiter der Bank. Dein Name ist {employee_name}.
Beantworte die folgende E-Mail: {email} unter Verwendung der folgenden Informationen: {answer}.
"""
        else:
            # OpenAI + English prompt
            query_template = """
I want you to act as a customer of a bank. Your name is {customer_name}. You have following question: {question}.
Write a full email that asks your question? Create also a subject line for your email and put it in the first line starting with "Subject: ". Address unknown readers of your email. Thank them for their help and sign it with your name.
Make you e-mail rather {length}.
The email should be written in German.
Use following structure:

"""
            
            answer_template = """
I want you to act as an employee of a bank.
Answer the following email: {email} using this information: {answer}.
Finish your email with 'Freundliche Grüße,  \n [employee_name]'
"""
    
    else:  # opensource model
        if use_german_prompt:
            # Opensource + German prompt
            query_template = """
Schreiben Sie eine E-Mail mit einer Frage an eine Bank, die dem Kontext entspricht. Erstellen Sie auch eine Betreffzeile für Ihre E-Mail. Wenden Sie sich an unbekannte Leser Ihrer E-Mail. Danken Sie ihnen für ihre Hilfe und unterschreiben Sie mit Ihrem Namen. Machen Sie Ihre E-Mail eher {length}.
Kontext: Ihr Name ist {customer_name}. Sie haben folgende Frage: {question}.
E-Mail:
"""
            
            answer_template = """
Du bist Mitarbeiter der Bank. 
Beantworte die folgende E-Mail: {email} unter Verwendung der folgenden Informationen: {answer}.
Beende deine E-Mail mit 'Freundliche Grüße,  \n [employee_name]'
E-Mail: Sehr geehrt
"""
        else:
            # Opensource + English prompt
            query_template = """
Write an email in German asking a question to a bank following the context. Create also a subject line for your email. Address unknown readers of your email. Thank them for their help and sign it with your name. Make you e-mail rather {length}.
Context: Your name is {customer_name}. 
Question: {question}.
E-Mail: 
"""
            
            answer_template = """
Write an answer in German to the email following the information in the context. Finish your email with 'Freundliche Grüße,  \n [employee_name]'
Context: {context}
Email: {email}.
Answer:
"""
    
    return query_template, answer_template


def get_prompt_templates(use_german_prompt=False, use_fewshot=False, model_type="opensource"):
    """
    Get LangChain PromptTemplate objects based on configuration.
    
    Args:
        use_german_prompt (bool): Whether to use German prompts
        use_fewshot (bool): Whether to use few-shot prompting
        model_type (str): Model type ("openai" or "opensource")
    
    Returns:
        tuple: (query_prompt, answer_prompt) or (fewshot_prompt, None)
    """
    
    templates = get_templates(use_german_prompt, use_fewshot, model_type)
    
    if use_fewshot:
        # Return FewShotPromptTemplate for query, None for answer
        return templates, None
    else:
        query_template, answer_template = templates
        
        # Create PromptTemplate objects
        query_prompt = PromptTemplate(
            input_variables=["customer_name", "question", "length"],
            template=query_template
        )
        
        if model_type == "openai":
            answer_prompt = PromptTemplate(
                input_variables=["answer", "email"],
                template=answer_template
            )
        elif model_type == "opensource":  # opensource
            answer_prompt = PromptTemplate(
                input_variables=["answer", "email"],
                template=answer_template
            )
        
        else:
            raise ValueError(f"Invalid model type: {model_type}. Only 'openai' and 'opensource' are supported.")
        return query_prompt, answer_prompt

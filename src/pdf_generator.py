import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

class PDFReportGenerator:
    @staticmethod
    def generate_report(output_path, raw_report_text, results):
        """
        Generates a clinical PDF report for the medical analysis.
        """
        # Create PDF document
        doc = SimpleDocTemplate(
            output_path,
            pagesize=letter,
            rightMargin=54,
            leftMargin=54,
            topMargin=54,
            bottomMargin=54
        )
        
        story = []
        styles = getSampleStyleSheet()
        
        # Define custom styles
        title_style = ParagraphStyle(
            'ReportTitle',
            parent=styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=22,
            leading=26,
            textColor=colors.HexColor('#1A365D'),
            spaceAfter=15
        )
        
        subtitle_style = ParagraphStyle(
            'ReportSubtitle',
            parent=styles['Normal'],
            fontName='Helvetica-Oblique',
            fontSize=10,
            leading=12,
            textColor=colors.HexColor('#4A5568'),
            spaceAfter=20
        )
        
        section_heading = ParagraphStyle(
            'SectionHeading',
            parent=styles['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=14,
            leading=18,
            textColor=colors.HexColor('#2C5282'),
            spaceBefore=15,
            spaceAfter=10,
            keepWithNext=True
        )
        
        body_style = ParagraphStyle(
            'ReportBody',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=10,
            leading=15,
            textColor=colors.HexColor('#2D3748')
        )
        
        meta_label_style = ParagraphStyle(
            'MetaLabel',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=10,
            leading=12,
            textColor=colors.HexColor('#2D3748')
        )
        
        meta_val_style = ParagraphStyle(
            'MetaValue',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=10,
            leading=12,
            textColor=colors.HexColor('#1A202C')
        )
        
        specialty_val_style = ParagraphStyle(
            'SpecialtyVal',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=12,
            leading=14,
            textColor=colors.HexColor('#2B6CB0')
        )

        # Header Title
        story.append(Paragraph("CLINICAL ANALYSIS REPORT", title_style))
        story.append(Paragraph("Intelligent Medical Report Understanding System (Healthcare NLP)", subtitle_style))
        story.append(Spacer(1, 10))
        
        # Metadata Table
        meta_data = [
            [
                Paragraph("Predicted Medical Specialty:", meta_label_style),
                Paragraph(f"{results['predicted_specialty']}", specialty_val_style),
                Paragraph("Analysis Model:", meta_label_style),
                Paragraph("Self-Attention Classifier", meta_val_style)
            ],
            [
                Paragraph("Confidence Score:", meta_label_style),
                Paragraph(f"{results['confidence']*100:.2f}%", meta_val_style),
                Paragraph("Processing Status:", meta_label_style),
                Paragraph("Completed", meta_val_style)
            ]
        ]
        
        meta_table = Table(meta_data, colWidths=[2.2*inch, 1.8*inch, 1.5*inch, 1.7*inch])
        meta_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F7FAFC')),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('PADDING', (0,0), (-1,-1), 8),
            ('LINEBELOW', (0,0), (-1,-1), 1, colors.HexColor('#E2E8F0')),
            ('LINEABOVE', (0,0), (-1,-1), 1, colors.HexColor('#E2E8F0')),
            ('LINELEFT', (0,0), (-1,-1), 1, colors.HexColor('#E2E8F0')),
            ('LINERIGHT', (0,0), (-1,-1), 1, colors.HexColor('#E2E8F0')),
        ]))
        story.append(meta_table)
        story.append(Spacer(1, 20))
        
        # Original Transcription Section
        story.append(Paragraph("Original Medical Transcription", section_heading))
        # Format raw text paragraphs
        raw_paragraphs = raw_report_text.split('\n')
        for para in raw_paragraphs:
            if para.strip():
                # Clean characters that cause xml parsing issues in reportlab
                clean_para = para.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                story.append(Paragraph(clean_para, body_style))
                story.append(Spacer(1, 8))
                
        story.append(Spacer(1, 15))
        
        # Diagnostic Importance Section
        story.append(Paragraph("Top Diagnostic Keywords & Attributions", section_heading))
        story.append(Paragraph("The following clinical terms significantly influenced the medical specialty classification, extracted using attention weight and gradient saliency metrics.", body_style))
        story.append(Spacer(1, 10))
        
        # Keywords Table
        keyword_headers = [
            Paragraph("Rank", meta_label_style),
            Paragraph("Clinical Term", meta_label_style),
            Paragraph("Attention Weight (Norm)", meta_label_style),
            Paragraph("Saliency Gradient (Norm)", meta_label_style),
            Paragraph("Combined Score", meta_label_style)
        ]
        
        keyword_data = [keyword_headers]
        
        top_words = results.get('top_diagnostic_words', [])
        for idx, item in enumerate(top_words[:10]):
            rank = str(idx + 1)
            word = item['word']
            attn = f"{item['norm_attention']:.4f}"
            saliency = f"{item['norm_saliency']:.4f}"
            combined = f"{item['importance']:.4f}"
            
            keyword_data.append([
                Paragraph(rank, meta_val_style),
                Paragraph(f"<b>{word}</b>", meta_val_style),
                Paragraph(attn, meta_val_style),
                Paragraph(saliency, meta_val_style),
                Paragraph(combined, meta_val_style)
            ])
            
        kw_table = Table(keyword_data, colWidths=[0.8*inch, 2.0*inch, 1.4*inch, 1.6*inch, 1.4*inch])
        kw_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#EDF2F7')),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('PADDING', (0,0), (-1,-1), 6),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E0')),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F7FAFC')]),
        ]))
        story.append(kw_table)
        
        # Build Document
        doc.build(story)

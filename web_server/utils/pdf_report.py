import io
import json
import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
import tempfile
from reportlab.pdfgen import canvas
from PyPDF2 import PdfMerger
import plotly.graph_objects as go
import pandas as pd


def create_analysis_pdf_report(analysis, result_id):
    """Create a PDF report of the differential analysis results"""
    result = analysis.analysis_results[result_id]
    
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=72)
    
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='Center', alignment=1))
    styles.add(ParagraphStyle(name='CustomTitle', parent=styles['Heading1'], alignment=1, spaceAfter=36))
    
    elements = []
    
    # Title
    target_cluster_name = result['target_cluster_name']
    control_cluster_name = result['control_cluster_name']
    title = Paragraph(f"Differential Protein Analysis Report<br/>{target_cluster_name} vs {control_cluster_name}", styles['Title'])
    elements.append(title)
    
    # Summary statistics
    elements.append(Paragraph("Analysis Summary", styles['Heading2']))
    
    summary_data = [
        ["Target", target_cluster_name],
        ["Compared to", control_cluster_name],
        ["Total proteins analyzed", str(result['stats']['total_proteins'])],
        ["Significantly upregulated", f"{result['stats']['upregulated']} proteins"],
        ["Significantly downregulated", f"{result['stats']['downregulated']} proteins"],
        ["Significance threshold", f"adj. p-value < {result['stats']['p_threshold']}, |log2FC| > {result['stats']['fc_threshold']}"]
    ]
    
    summary_table = Table(summary_data, colWidths=[2*inch, 3*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
        ('TEXTCOLOR', (0, 0), (0, -1), colors.black),
        ('ALIGN', (0, 0), (0, -1), 'LEFT'),
        ('ALIGN', (1, 0), (1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    elements.append(summary_table)
    elements.append(Spacer(1, 0.2*inch))
    
    with tempfile.TemporaryDirectory() as temp_dir:
        if 'cluster_plot' in result['plots']:
            cluster_plot_path = os.path.join(temp_dir, 'cluster_plot.png')
            plot_data = json.loads(result['plots']['cluster_plot'])
            save_plotly_figure_as_image(plot_data, cluster_plot_path)
            
            elements.append(Paragraph("Cluster Distribution", styles['Heading2']))
            elements.append(Image(cluster_plot_path, width=6*inch, height=4*inch))
            elements.append(Spacer(1, 0.2*inch))
        
        # Volcano plot
        if 'volcano_plot' in result['plots']:
            volcano_plot_path = os.path.join(temp_dir, 'volcano_plot.png')
            plot_data = json.loads(result['plots']['volcano_plot'])
            save_plotly_figure_as_image(plot_data, volcano_plot_path)
            
            elements.append(Paragraph("Volcano Plot", styles['Heading2']))
            elements.append(Image(volcano_plot_path, width=6*inch, height=4*inch))
            elements.append(Spacer(1, 0.2*inch))
        
        #differential expression statistics table
        elements.append(Paragraph("Differential Expression Statistics", styles['Heading2']))
        
        significant_proteins = [p for p in result['proteins'] if p['significant']]
        significant_proteins.sort(key=lambda x: abs(x['log2fc']), reverse=True)
        top_proteins = significant_proteins
        
        if top_proteins:
            protein_table_data = [["Protein", "Gene", "Log2FC", "Adj. p-value"]]
            
            for protein in top_proteins:
                gene_name = protein['gene_name'] if protein['gene_name'] != protein['name'] else ''
                log2fc = f"{protein['log2fc']:.2f}"
                adj_p = f"{protein['adj_p_value']:.2e}"
                
                protein_table_data.append([protein['name'], gene_name, log2fc, adj_p])
            
            protein_table = Table(protein_table_data, colWidths=[1.5*inch, 1.5*inch, 1*inch, 1.5*inch])
            protein_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            elements.append(protein_table)
        else:
            elements.append(Paragraph("No significant differentially expressed proteins found.", styles['Normal']))
        
        elements.append(Spacer(1, 0.2*inch))
        
        # Generate heatmap
        heatmap_plot = analysis.generate_heatmap(result_id, count=20)
        if heatmap_plot:
            heatmap_plot_path = os.path.join(temp_dir, 'heatmap_plot.png')
            plot_data = json.loads(heatmap_plot)
            save_plotly_figure_as_image(plot_data, heatmap_plot_path)
            
            elements.append(Paragraph("Heatmap of Top Differentially Expressed Proteins", styles['Heading2']))
            elements.append(Image(heatmap_plot_path, width=6*inch, height=5*inch))
            elements.append(Spacer(1, 0.2*inch))
        
        # GO Enrichment if available
        significant_proteins_list = [p['name'] for p in result['proteins'] if p['significant']]
        if len(significant_proteins_list) >= 5:
            go_plot = analysis._generate_go_enrichment_plot(significant_proteins_list)
            if go_plot:
                go_plot_path = os.path.join(temp_dir, 'go_plot.png')
                plot_data = json.loads(go_plot)
                
                is_empty_plot = False
                if 'layout' in plot_data and 'annotations' in plot_data['layout'] and plot_data['layout']['annotations']:
                    is_empty_plot = True
                
                if not is_empty_plot:
                    save_plotly_figure_as_image(plot_data, go_plot_path)
                    
                    elements.append(Paragraph("GO Enrichment Analysis", styles['Heading2']))
                    elements.append(Image(go_plot_path, width=6*inch, height=4*inch))
                    elements.append(Spacer(1, 0.2*inch))
        
        # Pathway Enrichment if available
        if len(significant_proteins_list) >= 5:
            pathway_plot = analysis._generate_pathway_enrichment_plot(significant_proteins_list)
            if pathway_plot:
                pathway_plot_path = os.path.join(temp_dir, 'pathway_plot.png')
                plot_data = json.loads(pathway_plot)
                
                is_empty_plot = False
                if 'layout' in plot_data and 'annotations' in plot_data['layout'] and plot_data['layout']['annotations']:
                    is_empty_plot = True
                
                if not is_empty_plot:
                    save_plotly_figure_as_image(plot_data, pathway_plot_path)
                    
                    elements.append(Paragraph("Pathway Enrichment Analysis", styles['Heading2']))
                    elements.append(Image(pathway_plot_path, width=6*inch, height=4*inch))
        
        doc.build(elements)
        
        pdf_data = buffer.getvalue()
        buffer.close()
        
        return pdf_data

def save_plotly_figure_as_image(plotly_figure, output_path):
    try:
        import plotly.graph_objects as go
        from plotly.io import write_image
        
        if isinstance(plotly_figure, dict):
            fig = go.Figure(plotly_figure)
        else:
            fig = plotly_figure
        
        fig.update_layout(
            width=1200,  
            height=900,  
            margin=dict(l=50, r=50, t=50, b=50)
        )
        
        write_image(fig, output_path, engine="kaleido", scale=2.0, format="png")
        
    except Exception as e:
        print(f"Error saving plotly figure: {e}")
        import traceback
        traceback.print_exc()
        
        from PIL import Image, ImageDraw
        img = Image.new('RGB', (1200, 900), color='white')
        d = ImageDraw.Draw(img)
        d.text((600, 450), f"Error generating plot: {str(e)}", fill='black')
        img.save(output_path, quality=95)  


def generate_pdf_report(uuid, paga_data, velocity_data, cluster_info, paga_params, velocity_params):
    try:
        merger = PdfMerger()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            cover_file = os.path.join(temp_dir, "cover.pdf")
            create_cover_page(cover_file, uuid, cluster_info, paga_params, velocity_params)
            merger.append(cover_file)
            
            # PAGA plot
            if 'paga' in paga_data:
                paga_fig = json.loads(paga_data['paga'])
                paga_file = os.path.join(temp_dir, "paga.pdf")
                paga_fig_obj = go.Figure(paga_fig)
                paga_fig_obj.update_layout(height=800, width=1000)
                paga_fig_obj.write_image(paga_file, format="pdf")
                merger.append(paga_file)
            
            # Pseudotime plot
            if 'pseudotime' in paga_data:
                pseudo_fig = json.loads(paga_data['pseudotime'])
                pseudo_file = os.path.join(temp_dir, "pseudotime.pdf")
                pseudo_fig_obj = go.Figure(pseudo_fig)
                pseudo_fig_obj.update_layout(height=800, width=1000)
                pseudo_fig_obj.write_image(pseudo_file, format="pdf")
                merger.append(pseudo_file)
            
            # Velocity plot
            if 'velocity' in velocity_data:
                velocity_fig = json.loads(velocity_data['velocity'])
                velocity_file = os.path.join(temp_dir, "velocity.pdf")
                velocity_fig_obj = go.Figure(velocity_fig)
                velocity_fig_obj.update_layout(height=800, width=1000)
                velocity_fig_obj.write_image(velocity_file, format="pdf")
                merger.append(velocity_file)
            
            # Merge all PDFs into one
            output_buffer = io.BytesIO()
            merger.write(output_buffer)
            merger.close()
            
            return output_buffer
            
    except Exception as e:
        raise Exception(f"Error generating PDF report: {str(e)}")

def create_cover_page(output_file, uuid, cluster_info, paga_params, velocity_params):
    """Create a cover page with metadata about the analysis"""
    c = canvas.Canvas(output_file, pagesize=letter)
    width, height = letter
    
    # Title
    c.setFont("Helvetica-Bold", 20)
    c.drawCentredString(width/2, height-50, "Trajectory Analysis Report")
    
    c.setFont("Helvetica", 12)
    c.drawString(50, height-100, f"Dataset ID: {uuid}")
    c.drawString(50, height-120, f"Report generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Parameters used
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height-160, "Analysis Parameters:")
    c.setFont("Helvetica", 12)
    
    # PAGA parameters
    y_pos = height-190
    c.drawString(70, y_pos, "PAGA+Pseudotime Parameters:")
    y_pos -= 20
    c.drawString(90, y_pos, f"Number of neighbors: {paga_params.get('neighbors', 15)}")
    y_pos -= 20
    c.drawString(90, y_pos, f"Root cluster: {paga_params.get('root_cluster', 'auto')}")
    
    # Velocity parameters
    y_pos -= 30
    c.drawString(70, y_pos, "Velocity Parameters:")
    y_pos -= 20
    c.drawString(90, y_pos, f"Smoothing factor: {velocity_params.get('smoothing', 0.8)}")
    y_pos -= 20
    c.drawString(90, y_pos, f"Arrow density: {velocity_params.get('subsample', 100)}")
    y_pos -= 20
    c.drawString(90, y_pos, f"Arrow scale: {velocity_params.get('scale', 1.0)}")
    
    # Cluster information
    if cluster_info:
        y_pos -= 40
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, y_pos, "Cluster Information:")
        c.setFont("Helvetica", 12)
        
        # Table header
        y_pos -= 30
        c.drawString(70, y_pos, "ID")
        c.drawString(120, y_pos, "Cell Type")
        c.drawString(300, y_pos, "Cell Count")
        
        # Draw line under header
        y_pos -= 5
        c.line(70, y_pos, 400, y_pos)
        y_pos -= 15
        
        # Table rows
        for cluster in cluster_info:
            if y_pos < 100: 
                c.showPage()
                y_pos = height - 50
                c.setFont("Helvetica-Bold", 14)
                c.drawString(50, y_pos, "Cluster Information (continued):")
                c.setFont("Helvetica", 12)
                y_pos -= 30
                
            c.drawString(70, y_pos, str(cluster['id']))
            c.drawString(120, y_pos, str(cluster['cellType']))
            c.drawString(300, y_pos, str(cluster['cellCount']))
            y_pos -= 20
    
    y_pos = min(y_pos, 100)
    c.setFont("Helvetica-Oblique", 10)
    c.drawString(50, 50, "Note: This report contains visualizations of trajectory and velocity analyses")
    c.drawString(50, 35, "generated with the parameters specified above.")
    
    c.save()
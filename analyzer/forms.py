from django import forms


class ReviewForm(forms.Form):
    """Form for submitting a product review for sentiment analysis."""

    review = forms.CharField(
        label="Product Review",
        widget=forms.Textarea(
            attrs={
                "rows": 4,
                "placeholder": "Enter a product review (e.g., The product is excellent and I love it.)",
            }
        ),
        error_messages={"required": "Please enter a review."},
    )

    def clean_review(self) -> str:
        review = self.cleaned_data.get("review", "").strip()
        if not review:
            raise forms.ValidationError("Please enter a review.")
        return review

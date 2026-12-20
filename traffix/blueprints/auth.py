from datetime import datetime
from urllib.parse import urlparse

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user
from flask_wtf import FlaskForm
from wtforms import BooleanField, PasswordField, StringField
from wtforms.validators import DataRequired, EqualTo, Length

from ..extensions import db
from ..models import User
from ..utils import audit

bp = Blueprint("auth", __name__)


class LoginForm(FlaskForm):
    username = StringField("Username", validators=[DataRequired(), Length(max=64)])
    password = PasswordField("Password", validators=[DataRequired(), Length(max=128)])
    remember = BooleanField("Keep me signed in")


class PasswordForm(FlaskForm):
    current_password = PasswordField("Current password", validators=[DataRequired()])
    new_password = PasswordField("New password", validators=[DataRequired(), Length(min=8, max=128)])
    confirm = PasswordField("Confirm new password", validators=[DataRequired(), EqualTo("new_password")])


def home_for(user):
    return url_for("dashboard.admin_dashboard") if user.is_admin else url_for("police.dashboard")


@bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(home_for(current_user))
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(username=form.username.data.strip()).first()
        if user and user.check_password(form.password.data):
            if not user.is_active:
                audit("login_blocked", "user", user.id, "Inactive account", user_id=user.id)
                flash("This account has been deactivated. Contact the administrator.", "danger")
                return render_template("auth/login.html", form=form)
            login_user(user, remember=form.remember.data)
            user.last_login_at = datetime.now()
            db.session.commit()
            audit("login", "user", user.id, f"Role: {user.role}")
            nxt = request.args.get("next")
            if nxt and urlparse(nxt).netloc == "" and nxt.startswith("/"):
                return redirect(nxt)
            return redirect(home_for(user))
        audit("login_failed", "user", None, f"username={form.username.data[:64]}")
        flash("Invalid username or password.", "danger")
    return render_template("auth/login.html", form=form)


@bp.route("/logout", methods=["POST"])
@login_required
def logout():
    audit("logout", "user", current_user.id)
    logout_user()
    flash("You have been signed out.", "info")
    return redirect(url_for("auth.login"))


@bp.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    form = PasswordForm()
    if form.validate_on_submit():
        if not current_user.check_password(form.current_password.data):
            flash("Current password is incorrect.", "danger")
        else:
            current_user.set_password(form.new_password.data)
            db.session.commit()
            audit("password_changed", "user", current_user.id)
            flash("Password updated successfully.", "success")
            return redirect(url_for("auth.profile"))
    return render_template("auth/profile.html", form=form)

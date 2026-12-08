-- Gordon: dull to prevent the next damage dealt to Gordon this turn.
return { activated = { dull_source = true, on_resolve = function(ctx) ctx:source():prevent_next_damage() end } }

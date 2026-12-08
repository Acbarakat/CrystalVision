-- Alma: Ovelia makes her cheaper; dull to draw then discard.
return {
    cost_reduction = { amount = 1, control_name = "Ovelia" },
    activated = { dull_source = true, on_resolve = function(ctx)
        ctx:draw(1); ctx:discard_card_mandatory()
    end }
}

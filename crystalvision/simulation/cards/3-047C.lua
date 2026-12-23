-- Cannoneer (3-047C): When Cannoneer enters the field, choose up to 2
-- Forwards opponent controls. Dull them and Freeze them.
return {
    on_enter = function(ctx)
        for _, target in ipairs(ctx:choose_targets({ kind = "Forward", scope = "opponent", count = 2, up_to = true })) do
            target:dull()
            target:freeze()
        end
    end,
}

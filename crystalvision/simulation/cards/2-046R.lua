-- Laguna: First Strike. When Laguna attacks, choose 1 dull Forward opponent
-- controls. Freeze it.
return {
    keywords = { "First Strike" },
    on_attack = function(ctx)
        local target = ctx:choose_target({
            kind = "Forward", scope = "opponent", dull = true,
        })
        if target then target:freeze() end
    end,
}

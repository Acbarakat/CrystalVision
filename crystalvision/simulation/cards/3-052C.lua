-- Dancer (3-052C): 《ダル》: Deal 1000 damage to all the Forwards opponent
-- controls.
return {
    activated = {
        dull_source = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
                forward:deal_damage(1000)
            end
        end,
    },
}

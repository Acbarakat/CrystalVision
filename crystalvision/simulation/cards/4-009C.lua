-- Ranger (4-009C): Haste. When Ranger attacks, deal 2000 damage to all the
-- Forwards opponent controls.
return {
    on_attack = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
            forward:deal_damage(2000)
        end
    end,
}

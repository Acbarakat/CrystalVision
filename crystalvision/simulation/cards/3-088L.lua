-- Delita (3-088L): When Delita is chosen by an ability of a Character your
-- opponent controls, break that Character.
-- When Delita is chosen by a Summon of your opponent, deal 1 point of damage
-- to your opponent.
return {
    on_chosen_by_opponent = function(ctx)
        if ctx:chooser_is_summon() then
            ctx:damage_player("opponent", 1)
            return
        end
        local chooser = ctx:chooser()
        if chooser then chooser:destroy() end
    end,
}
